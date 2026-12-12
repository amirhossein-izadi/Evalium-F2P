import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evalium.generation.tools.base_examples import BaseExamples, FindBaseExamples


class BaseExampleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base = root / "base"
        self.docs = self.base / "docs"
        self.docs.mkdir(parents=True)
        self.tool = BaseExamples(self.base)
        (self.docs / "usage.rst").write_text("Before\nUse the public API\nAfter\n")
        (self.base / "test_api.py").write_text("def test_api():\n    assert public() == 7\n")
        hidden = root / "head"
        hidden.mkdir()
        (hidden / "test_new.py").write_text("public unreleased test")
        (self.base / "test_link.py").symlink_to(hidden / "test_new.py")
        (self.base / "tests").symlink_to(hidden, target_is_directory=True)

    def search(self, **kwargs):
        return json.loads(self.tool(FindBaseExamples(query="PUBLIC", **kwargs)).payload)

    def test_static_draft_context_cites_old_signatures_and_prioritizes_the_public_caller(self):
        from evalium.generation.writer_context import draft_context

        head = self.base.parent / "head"
        (self.base / "api.py").write_text(
            "class API:\n    def read(self, mode='old'):\n        return self._load(mode)\n"
            "    def _load(self, mode):\n        return mode\n"
        )
        (head / "api.py").write_text(
            "# Added heading\n" * 8 + "class API:\n"
            "    def read(self, mode='head_only'):\n        return self._load(mode)\n"
            "    def _load(self, mode):\n        return 'head_only'\n"
        )
        (self.base / "test_reader.py").write_text(
            "from api import API\n\ndef test_reader():\n    assert API().read() == 'old'\n"
        )
        (self.base / "linked.py").symlink_to(head / "api.py")
        result = draft_context(self.base, "Fix _load(mode).", "", {
            "api.py": [13], "../head/api.py": [13], "linked.py": [13], "test_reader.py": [1],
        }, head=head)
        entry, = result["access"]["entries"]
        self.assertEqual(entry["path"], "api.py")
        self.assertEqual(entry["focal"], {"symbol": "API._load", "line": 4, "signature": "API._load(self, mode)"})
        caller, = entry["possible_callers"]
        self.assertEqual(caller, {"symbol": "API.read", "line": 2, "signature": "API.read(self, mode='old')",
                                  "call_line": 3})
        self.assertEqual(result["example"]["path"], "test_reader.py")
        self.assertNotIn("head_only", json.dumps(result))

    def test_cited_lines_are_from_the_base_and_corpus_only(self):
        docs = self.search(corpus="docs")
        hit, = docs["matches"]
        self.assertEqual((hit["path"], hit["line"], hit["start_line"]), ("docs/usage.rst", 2, 1))
        self.assertEqual(hit["lines"], ["Before", "Use the public API", "After"])
        row, = self.search(corpus="tests")["matches"]
        self.assertEqual((row["path"], row["line"]), ("test_api.py", 2))
        for path in ["../head/test_new.py", "test_link.py", "tests/test_new.py", "docs/usage.rst"]:
            self.assertEqual(self.search(corpus="tests", path=path)["status"], "path_outside_corpus")

    def test_base_routes_resolve_relative_aliases_and_private_intermediaries(self):
        from evalium.generation.writer_context import draft_context

        head = self.base.parent / "head"
        for tree in (self.base, head):
            (tree / "pkg").mkdir()
            (tree / "pkg").joinpath("impl.py").write_text(
                "def _focal(value):\n    return " + ("value" if tree == self.base else "'head_only'") + "\n"
            )
        (self.base / "pkg/adapter.py").write_text(
            "from .impl import _focal as convert\n"
            "def _relay(value):\n    return convert(value)\n"
            "def shadow(convert):\n    return convert(1)\n"
        )
        (self.base / "pkg/api.py").write_text(
            "from . import adapter as layer\n"
            "def public_api(value):\n    return layer._relay(value)\n"
            "def named_in_issue(value):\n    return value\n"
        )
        (self.base / "test_api.py").write_text("def test_named():\n    assert named_in_issue(1) == 1\n")
        (head / "pkg/head.py").write_text("def other():\n    return 'head_only'\n")
        args = self.base, "Correct named_in_issue(value).", "", {"pkg/impl.py": [2]}
        context = draft_context(*args, head=head, access_mode="routes")
        entry, = context["access"]["entries"]
        route, = entry["possible_routes"]
        self.assertEqual([step["symbol"] for step in route], ["public_api", "_relay"])
        self.assertEqual([step["call_line"] for step in route], [3, 3])
        self.assertEqual(context["queries"][0]["symbol"], "named_in_issue")
        self.assertEqual(context["access"]["route_search"]["modules_parsed"], 3)
        self.assertNotIn("head_only", json.dumps(context))
        plain = draft_context(*args, head=head)
        self.assertNotIn("possible_routes", plain["access"]["entries"][0])

    def test_routes_keep_distinct_paths_through_a_shared_helper(self):
        from evalium.generation.access_context import access_hints

        head = self.base.parent / "head"
        (self.base / "impl.py").write_text("def _focal():\n    return 0\n")
        (head / "impl.py").write_text("def _focal():\n    return 1\n")
        service = self.base / "service.py"
        source = (
            "from impl import _focal\n"
            "def _left(): return _focal(), _shared()\n"
            "def _right(): return _focal()\n"
            "def _shared(): return _left(), _right()\n"
            "def public(): return _shared()\n"
        )
        service.write_text(source)

        def routes():
            result = access_hints(self.base, head, {"impl.py": [2]}, mode="routes")
            entry, = result["entries"]
            return [[step["symbol"] for step in route] for route in entry["possible_routes"]]

        self.assertEqual(routes(), [["public", "_shared", "_left"], ["public", "_shared", "_right"]])
        # A distinct public entry point takes priority over an alternate route
        # from the same entry point, even if it is discovered later.
        service.write_text(source + "def _bridge(): return _right()\ndef public_other(): return _bridge()\n")
        self.assertEqual(routes(), [["public", "_shared", "_left"], ["public_other", "_bridge", "_right"]])

    def test_routes_bound_the_number_of_paths_explored(self):
        from unittest.mock import patch

        from evalium.generation.access_routes import entry_routes

        path = Path("service.py")
        focal, relay, public = [(path, None, name) for name in ("_focal", "_relay", "public")]
        edges = {focal: {relay: 1}, relay: {public: 2}}
        with patch("evalium.generation.access_routes.MAX_SEARCH_STATES", 2):
            self.assertEqual(entry_routes(focal, edges), [])
        with patch("evalium.generation.access_routes.MAX_SEARCH_STATES", 3):
            self.assertEqual(entry_routes(focal, edges), [((public, 2), (relay, 1))])

    def test_observable_categories_exclude_head_values_and_nested_definitions(self):
        from evalium.generation.access_context import access_hints

        head = self.base.parent / "head"
        source = ("class API:\n    def read(self):\n"
                  "        def nested():\n            raise ValueError('hidden')\n"
                  "        self.secret_head_name = 'head_only'\n"
                  "        return 'head_only'\n")
        (self.base / "api.py").write_text("class API:\n    def read(self):\n        return 0\n")
        (head / "api.py").write_text(source)
        found = access_hints(self.base, head, {"api.py": [4, 5, 6]}, mode="observables")
        self.assertEqual(found["entries"][0]["observable_kinds"], [
            "return_value", "state_observable_via_public_api",
        ])
        self.assertNotIn("head_only", json.dumps(found))
        self.assertNotIn("secret_head_name", json.dumps(found))
        self.assertNotIn("possible_routes", found["entries"][0])

    def test_overwide_search_preserves_matches_and_discloses_the_context_window(self):
        (self.docs / "usage.rst").write_text("before\n" * 35 + "public\n" + "after\n" * 35)
        prior = self.search(corpus="docs", context_lines=10)
        response = self.search(corpus="docs", context_lines=30)
        self.assertEqual(response["matches"], prior["matches"])
        self.assertEqual(len(response["matches"][0]["lines"]), 21)
        self.assertEqual(response["context_limit_per_side"], 10)
        self.assertEqual(response["requested_context_lines"], 30)
        self.assertIn("read_source", response["continuation"])
        self.assertNotIn("continuation", prior)
        with self.assertRaises(ValueError):
            FindBaseExamples(query="PUBLIC", corpus="tests", context_lines=-1)

    def test_result_and_byte_limits_are_visible(self):
        (self.docs / "extra.md").write_text("public\n" * 8)
        response = self.search(corpus="docs", context_lines=0)
        self.assertEqual(response["status"], "result_limit")
        self.assertEqual(len(response["matches"]), 4)
        self.tool.MAX_SCAN_BYTES = 1
        self.assertEqual(self.search(corpus="docs")["status"], "scan_limit")
        self.tool.MAX_FILE_BYTES = 1
        limited = self.search(corpus="docs")
        self.assertEqual(limited["matches"], [])
        self.assertEqual(limited["skipped_files"], 2)

    def test_repair_cites_only_relevant_base_import_and_nearest_fixture(self):
        from evalium.generation.writer_context import repair_context

        integration = self.base / "integration"
        integration.mkdir()
        (self.base / "conftest.py").write_text(
            "import pytest\n@pytest.fixture\ndef client():\n    return WrongClient()\n")
        conf = integration / "conftest.py"
        conf.write_text("from pytest import fixture as make\n@make(name='client')\n"
                        "def make_client():\n    return Client()\n")
        (integration / "test_reader.py").write_text(
            "from lib import Reader\nfrom irrelevant import Else\n\n\n"
            "def test_a(client, unused):\n    assert Reader(client).read()\n")
        draft = {"observations": [{"status": "passed", "revision": r} for r in ("base", "head")]}
        info = repair_context(self.base, "from lib import Reader as R\nR()", draft,
                              changed_paths=["lib/reader.py"])
        example, = info["examples"]
        self.assertEqual(example["line"], 6)
        fixture, imported = example["base_setup"]
        self.assertEqual((fixture["path"], fixture["start_line"], fixture["end_line"]),
                         ("integration/conftest.py", 2, 4))
        self.assertEqual(imported["lines"], ["from lib import Reader"])
        self.assertNotIn("base_setup", str(repair_context(self.base, "R()", draft, retrieve=False)))

    def test_fixture_lookup_does_not_follow_external_conftest_symlink(self):
        (self.base / "test_api.py").write_text("def test_api(client):\n    assert public(client)\n")
        external = self.base.parent / "outside_conftest.py"
        external.write_text("import pytest\n@pytest.fixture\ndef client(): return 'private'\n")
        (self.base / "conftest.py").symlink_to(external)
        match, = self.search(corpus="tests")["matches"]
        self.assertEqual(self.tool.setup_evidence(match), [])

    def test_shared_draft_search_reports_unavailable_and_excludes_declarations(self):
        from evalium.generation.writer_context import draft_context

        path = self.base / "test_parser.py"
        path.write_text("# Parser()\n\ndef Parser(): pass\n")
        args = self.base, "get(x) only", "@@ -1,2 +1,4 @@ class Parser:", ["parser.py"]
        info = draft_context(*args)
        self.assertEqual(info["status"], "no_cited_call")
        self.assertEqual([q["symbol"] for q in info["queries"]], ["Parser"])
        self.assertEqual(draft_context(self.base, "len(x)", "+ return 42", [])["status"], "no_public_api")
