"""Regression checks for generation isolation and experiment interpretation."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from evalium.agent import CandidateReviewer, SourceReader, ReadSource, SubmitTest, select_candidate
from evalium.case import Instance, prepare, sha
from evalium.sandbox import Sandbox
from evalium.study import freeze, read_frozen

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "evalium-dev:py39-pytest835"


class ProtocolTest(unittest.TestCase):
    def test_freeze_detects_candidate_mutation(self):
        instance = Instance.load("psf__requests-1142")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "generation"
            run.mkdir()
            candidate = b"test artifact"
            (run / "selected.py").write_bytes(candidate)
            (run / "report.json").write_text(json.dumps({
                "instance": instance.instance_id, "base_commit": instance.base_commit,
                "patch_sha256": instance.patch_sha256, "candidate_sha256": sha(candidate),
                "generation": {"model": "mock-model", "guided": False},
            }))
            frozen = Path(tmp) / "frozen"
            freeze([run], frozen)
            self.assertEqual(len(read_frozen(frozen)), 1)
            (frozen / "candidate-1.py").write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "Frozen candidate"):
                read_frozen(frozen)

    def test_source_reader_only_opens_allowlisted_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "permitted.py").write_text("SHOW_THIS")
            (path / "hidden.py").write_text("HIDDEN_SENTINEL")
            reader = SourceReader(path, ["permitted.py"])
            self.assertIn("SHOW_THIS", reader(ReadSource(path="permitted.py")).payload)
            for proposed in ("hidden.py", "../../hidden.py", str(path / "hidden.py")):
                self.assertNotIn("HIDDEN_SENTINEL", reader(ReadSource(path=proposed)).payload)


@unittest.skipUnless(os.getenv("EVALIUM_DOCKER_TESTS") == "1" and shutil.which("docker"),
                     "Container integration is enabled with EVALIUM_DOCKER_TESTS=1")
class FeedbackIntegrationTest(unittest.TestCase):
    def test_extension_preserves_get_and_checks_post_before_selection(self):
        from evalium.generation.final_selection import score_screened
        from evalium.generation.selection import head_coverage

        draft = (ROOT / "examples/requests-1142/test_bodyless_get.py").read_text()
        post = '''import unittest
from requests import Request
class Post(unittest.TestCase):
    def test_no_body(self):
        post = Request("POST", "http://example.org/").prepare()
        self.assertEqual(post.headers["Content-Length"], "0")
'''
        with tempfile.TemporaryDirectory() as tmp, prepare(
            ROOT / ".evalium-cache", Instance.load("psf__requests-1142")
        ) as snapshots:
            box = Sandbox(snapshots, IMAGE)
            stage = Path(tmp)
            reviewer = CandidateReviewer(box, stage, guided=False)
            reviewer(SubmitTest(behavior="Bodyless GET omits the header.", source=draft))
            reviewer.scenario_anchor = draft.encode()
            reviewer(SubmitTest(behavior="Bodyless POST sends zero length.", source=post))
            anchor, combined = reviewer.attempts
            selected, _ = select_candidate(reviewer.attempts, prefer_revision_on_tie=True)
            self.assertIs(selected, combined)
            self.assertLess(head_coverage(anchor)[1], head_coverage(combined)[1])
            _, score = score_screened(box, stage, selected)
            self.assertTrue(score["behavioral_candidate"] and score["p2p"]["passed"])
            self.assertEqual(score["assertion_audit"]["status"], "base_passes_without_check")
            wrong = stage / "wrong"
            wrong.mkdir()
            invalid = CandidateReviewer(box, wrong, guided=False)
            invalid.attempts.append(anchor)
            invalid.scenario_anchor = draft.encode()
            invalid(SubmitTest(behavior="Deliberately wrong POST expectation.", source=post.replace('"0"', '"1"')))
            self.assertFalse(invalid.attempts[-1]["behavioral_candidate"])
            self.assertIs(select_candidate(invalid.attempts, prefer_revision_on_tie=True)[0], anchor)

    def test_partial_stdout_does_not_hide_the_worker_result(self):
        source = b"""import unittest
class OutputTest(unittest.TestCase):
    def test_write(self):
        print("partial diagnostic", end="")
        raise ValueError("unavailable")
"""
        with prepare(ROOT / ".evalium-cache", Instance.load("psf__requests-1142")) as case:
            box = Sandbox(case, IMAGE)
            result = box.observe("base", source)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["exception"], "ValueError")
            ambiguous = source.replace(b"partial diagnostic", b"EVALIUM_RESULT={}")
            self.assertEqual(box.observe("base", ambiguous)["status"], "runner_error")

    def test_dynamic_access_context_reaches_openhands_before_a_real_f2p_screen(self):
        from unittest.mock import patch

        from litellm import ModelResponse
        from pydantic import SecretStr

        from evalium.agent import generate_pair
        from evalium.provider import Provider

        instance = Instance.load("psf__requests-1142")
        source = (ROOT / "examples/requests-1142/test_bodyless_get.py").read_text()
        requests = []

        def submit_control(**request):
            requests.append(request)
            message = {"role": "assistant", "tool_calls": [{
                "id": f"call-{len(requests)}", "type": "function", "function": {
                    "name": "submit_test", "arguments": json.dumps({
                        "behavior": "Bodyless GET must omit Content-Length per the issue.",
                        "source": source,
                    }),
                },
            }]}
            return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}],
                                 usage={"prompt_tokens": 30, "completion_tokens": 10})

        with tempfile.TemporaryDirectory() as tmp, prepare(ROOT / ".evalium-cache", instance) as case:
            root = Path(tmp)
            sandbox = Sandbox(case, IMAGE)
            provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=submit_control):
                histories = generate_pair(sandbox, provider, root, direct_draft=True,
                                          refinement_protocol="matched", draft_access_context="dynamic",
                                          feedback_policy="structured")
            raw = (root / "draft" / "base-usage.json").read_bytes()
            evidence = json.loads(raw)
            self.assertEqual(evidence["access"]["status"], "found")
            self.assertEqual(evidence["access"]["mode"], "dynamic")
            self.assertTrue(any(entry["possible_callers"] for entry in evidence["access"]["entries"]))
            self.assertIn("dynamic_base_access", str(requests[0]["messages"]))
            self.assertIn(evidence["access"]["trace"]["status"], {"found", "no_observed_path"})
            self.assertIn("first_base_failure", str(requests[1]["messages"]))
            self.assertNotIn("first_base_detail", str(requests[1]["messages"]))
            for arm in ("baseline", "guided"):
                self.assertTrue(histories[arm][0]["behavioral_candidate"])
                protocol = json.loads((root / arm / "protocol.json").read_bytes())
                self.assertEqual(protocol["draft_base_usage_sha256"], sha(raw))
                self.assertEqual(protocol["feedback_policy"], "structured")
                self.assertIn("draft_access_dynamic.md", protocol["prompts"]["asset_sha256"])

    def test_guided_arm_returns_a_real_missing_line(self):
        case = Instance.load("psf__requests-1142")
        source = (ROOT / "examples/requests-1142/test_bodyless_get.py").read_text()
        submission = SubmitTest(behavior="Bodyless GET must omit Content-Length per the issue.", source=source)
        with tempfile.TemporaryDirectory() as tmp, prepare(ROOT / ".evalium-cache", case) as snapshots:
            sandbox = Sandbox(snapshots, IMAGE)
            outputs = []
            for guided in (False, True):
                destination = Path(tmp) / str(guided)
                destination.mkdir()
                outputs.append(json.loads(CandidateReviewer(sandbox, destination, guided)(submission).payload))
        baseline, guided = outputs
        self.assertTrue(baseline["behavioral_candidate"])
        missing = guided.pop("uncovered_changed_lines")
        self.assertEqual(missing, [{"file": "requests/models.py", "line": 396}])
        self.assertEqual(baseline, guided)

    def test_revision_must_add_coverage_without_giving_up_the_flip(self):
        case = Instance.load("psf__requests-1142")
        draft = (ROOT / "examples/requests-1142/test_bodyless_get.py").read_text()
        expanded = draft + (
            '        post = Request("POST", "http://example.org/").prepare()\n'
            '        self.assertEqual(post.headers["Content-Length"], "0")\n'
        )
        with tempfile.TemporaryDirectory() as tmp, prepare(ROOT / ".evalium-cache", case) as snapshots:
            reviewer = CandidateReviewer(Sandbox(snapshots, IMAGE), Path(tmp), guided=False)
            for source in (draft, expanded):
                reviewer(SubmitTest(behavior="GET omits Content-Length with no body.", source=source))
        initial, revision = reviewer.attempts
        self.assertTrue(initial["behavioral_candidate"])
        self.assertTrue(revision["behavioral_candidate"])
        self.assertEqual(select_candidate([initial, revision])[0]["artifact"], "candidate-2.py")
        self.assertEqual(select_candidate([revision, initial])[0]["artifact"], "candidate-2.py")
        invalid = {**revision, "behavioral_candidate": False}
        self.assertEqual(select_candidate([initial, invalid])[0]["artifact"], "candidate-1.py")
