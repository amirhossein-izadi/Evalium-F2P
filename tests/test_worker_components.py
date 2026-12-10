"""Model-free, daemon-free tests for evaluation, provisioning and cached inputs."""
import ast
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evalium.cache import materialize
from evalium.evaluation import final_score
from evalium.images import resolve
from evalium.oracles import audit_assertion, neutralize


class CacheTests(unittest.TestCase):
    def test_parallel_workers_share_one_complete_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "archives/input.tar"
            writes = []
            def put(stream):
                writes.append(1)
                stream.write(b"content")
            with ThreadPoolExecutor(4) as executor:
                hits = list(executor.map(lambda _: materialize(target, put)[1], range(8)))
            self.assertEqual(hits.count(False), 1)
            self.assertEqual(len(writes), 1)
            target.write_bytes(b"truncated")
            self.assertFalse(materialize(target, put)[1])
            self.assertEqual(target.read_bytes(), b"content")

    def test_failed_download_never_becomes_a_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "archive"
            with self.assertRaisesRegex(ValueError, "Checksum"):
                materialize(target, lambda s: s.write(b"bad"), expected=sha256(b"ok").hexdigest())
            self.assertFalse(target.exists())
            def interrupted(stream):
                stream.write(b"unfinished")
                raise OSError("connection lost")
            with self.assertRaises(OSError):
                materialize(target, interrupted)
            self.assertFalse(target.exists())


class ImageTests(unittest.TestCase):
    spec = SimpleNamespace(instance_image_key="project:tag", base_image_key="base:x", env_image_key="env:y")
    item = {"Id": "sha256:example", "RepoDigests": ["repo@digest"]}

    def test_published_pull_only_on_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp, patch("evalium.images.inspect", side_effect=[None, self.item, self.item]), patch("evalium.images.subprocess.run") as run:
            self.assertEqual(resolve(Path(tmp), self.spec).action, "pulled")
            self.assertEqual(resolve(Path(tmp), self.spec).action, "cache_hit")
            run.assert_called_once_with(["docker", "pull", "--platform", "linux/amd64", "project:tag"], check=True, timeout=3600)

    def test_upstream_build_and_cached_only_policy(self):
        with tempfile.TemporaryDirectory() as tmp, patch("evalium.images.inspect", side_effect=[None, self.item, None]), patch("evalium.images.build_layers") as build:
            self.assertEqual(resolve(Path(tmp), self.spec, source="build").action, "built")
            with self.assertRaisesRegex(ValueError, "cached image"):
                resolve(Path(tmp), self.spec, policy="cached")
            build.assert_called_once_with(self.spec)

    def test_pin_never_falls_back_to_mutable_tag(self):
        with tempfile.TemporaryDirectory() as tmp, patch("evalium.images.inspect", return_value=None), patch("evalium.images.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "cached image"):
                resolve(Path(tmp), self.spec, pinned="sha256:original")
            run.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_intervention_preserves_operands_and_other_checks(self):
        s = b"def test_x(self):\n    self.assertEqual(read(), 7)\n    self.assertTrue(other())\n"
        edited, kind = neutralize(s, 2)
        self.assertEqual(kind, "assertEqual")
        self.assertIn(b"self.assertTrue(other())", edited)
        self.assertIn(b"(read(), 7)", edited)
        ast.parse(edited)

    def test_ambiguous_checks_and_context_managers_abstain(self):
        self.assertIsNone(neutralize(b"self.assertTrue(x); self.assertFalse(y)", 1))
        self.assertIsNone(neutralize(b"with self.assertRaises(Exception):\n    f()", 1))

    def test_final_report_contains_independent_diagnostic(self):
        s = b"def test_value(self):\n    self.assertEqual(4, 5)\n"
        before = {"revision": "base", "status": "assertion_failure", "exception": "AssertionError",
                  "test": "test_value", "in_test_body": True, "test_line": 2}
        after = {"revision": "head", "status": "passed", "test": "test_value", "changed_lines": {}}
        sandbox = Mock()
        sandbox.verify.return_value = {"observations": [before, after] * 3, "stable_flip": True, "behavioral_candidate": True}
        def observe(side, candidate, mode="candidate"):
            if mode == "candidate":
                self.assertNotEqual(candidate, s)
            return {"revision": side, "status": "passed", "test": "test_value", "panel": {"status": "passed"}}
        sandbox.observe.side_effect = observe
        result = final_score(sandbox, s, audit=True)
        self.assertEqual(result["verdict"], "behavioral_candidate_pending_review")
        self.assertEqual(result["assertion_audit"]["status"], "base_passes_without_check")
        self.assertEqual(len(result["assertion_audit"]["observations"]), 4)
        sandbox.verify.assert_called_once_with(s, repeats=3)

    def test_exception_path_does_not_get_assertion_credit(self):
        sandbox = Mock()
        score = {"behavioral_candidate": True, "p2p": {"passed": True},
                 "observations": [{"revision": "base", "status": "error"}]}
        self.assertEqual(audit_assertion(sandbox, b"", score)["status"], "exception_before_assertion")
        sandbox.observe.assert_not_called()


class SubmissionTests(unittest.TestCase):
    def test_external_candidate_uses_the_same_scorer_without_provider(self):
        from evalium import verified as backend
        from contextlib import contextmanager

        adapter = SimpleNamespace(
            image="sha256:made-up", provisioning={"action": "cache_hit"},
            observe=lambda revision, candidate, mode: {"status": "passed", "revision": revision})
        @contextmanager
        def environment(*args, **kwargs):
            yield "synthetic", adapter, [{"target": "old_test"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.py"
            source.write_bytes(b"synthetic test source")
            args = SimpleNamespace(instance_id="sample__calc-1", candidate=source, output=root / "report",
                                   cache=root / "cache", image_source="published", image_policy="cached")
            record = {"behavioral_candidate": True, "p2p": {"passed": True}, "verdict": "behavioral_candidate_pending_review"}
            with patch.object(backend, "load_public", return_value=[{"instance_id": args.instance_id, "patch": "delta",
                                                                      "base_commit": "base"}]), patch.object(
                    backend, "prepare_verified", environment), patch("evalium.evaluation.final_score",
                    return_value=record) as score, patch("evalium.provider.Provider.load") as provider:
                self.assertEqual(backend.evaluate_submission(args), 0)
                provider.assert_not_called()
                score.assert_called_once_with(adapter, source.read_bytes(), audit=True)
            self.assertEqual((args.output / "selected.py").read_bytes(), source.read_bytes())


class RecipeTests(unittest.TestCase):
    def test_recipe_cache_preserves_upstream_spec_and_excludes_developer_data(self):
        from swebench.harness.test_spec.test_spec import TestSpec
        from evalium.images import recipe

        spec = TestSpec(instance_id="fixture", repo="psf/requests", version="x", repo_script_list=[], eval_script_list=[],
                        env_script_list=[], arch="x86_64", FAIL_TO_PASS=[], PASS_TO_PASS=[], language="py",
                        docker_specs={}, namespace="swebench")
        row = {"instance_id": "fixture", "repo": "psf/requests", "base_commit": "rev", "version": "x",
               "environment_setup_commit": "envrev", "test_patch": "HIDDEN", "FAIL_TO_PASS": ["HIDDEN"]}
        with tempfile.TemporaryDirectory() as tmp, patch("swebench.harness.test_spec.test_spec.make_test_spec", return_value=spec) as build:
            self.assertEqual(recipe(Path(tmp), row, "published"), spec)
            self.assertEqual(recipe(Path(tmp), row, "published"), spec)
            build.assert_called_once()
            supplied = build.call_args.args[0]
            self.assertEqual(supplied["test_patch"], "")
            self.assertNotIn("FAIL_TO_PASS", supplied)
            self.assertEqual(supplied["environment_setup_commit"], "envrev")
            recipe(Path(tmp), {**row, "environment_setup_commit": "other"}, "published")
            self.assertEqual(build.call_count, 2)


class VerdictTests(unittest.TestCase):
    def test_failure_taxonomy_has_distinct_evidence(self):
        from evalium.evaluation import verdict
        for base, head, expected in [
            (["load_error"] * 3, ["passed"] * 3, "invalid_candidate"),
            (["passed"] * 3, ["passed"] * 3, "passes_on_both"),
            (["assertion_failure"] * 3, ["assertion_failure"] * 3, "fails_on_fixed_revision"),
            (["assertion_failure", "passed", "assertion_failure"], ["passed"] * 3, "inconsistent_replays"),
            (["runner_error"] * 3, ["passed"] * 3, "infrastructure_failure"),
        ]:
            with self.subTest(expected=expected):
                observations = [{"revision": revision, "status": status}
                                for revision, statuses in [("base", base), ("head", head)] for status in statuses]
                self.assertEqual(verdict({"observations": observations}), expected)


class DjangoCandidateTests(unittest.TestCase):
    def test_explicit_configuration_takes_precedence_and_implicit_auth_is_available(self):
        from evalium.worker.django_candidate import configure_candidate

        settings = Mock(configured=False)
        django = SimpleNamespace(setup=Mock())
        modules = {"django": django, "django.conf": SimpleNamespace(settings=settings)}
        with patch.dict("sys.modules", modules), patch.dict("os.environ", {}, clear=True):
            configure_candidate("from django.conf import settings as local\nlocal.configure(INSTALLED_APPS=[])\n")
            settings.configure.assert_not_called()
            django.setup.assert_not_called()
            configure_candidate("from django.contrib.auth.forms import AuthenticationForm\n")
        self.assertEqual(settings.configure.call_args.kwargs["INSTALLED_APPS"],
                         ["django.contrib.contenttypes", "django.contrib.auth"])
        django.setup.assert_called_once()
