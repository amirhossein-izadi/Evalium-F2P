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

    def test_cited_lines_are_from_the_base_and_corpus_only(self):
        docs = self.search(corpus="docs")
        hit, = docs["matches"]
        self.assertEqual((hit["path"], hit["line"], hit["start_line"]), ("docs/usage.rst", 2, 1))
        self.assertEqual(hit["lines"], ["Before", "Use the public API", "After"])
        row, = self.search(corpus="tests")["matches"]
        self.assertEqual((row["path"], row["line"]), ("test_api.py", 2))
        for path in ["../head/test_new.py", "test_link.py", "tests/test_new.py", "docs/usage.rst"]:
            self.assertEqual(self.search(corpus="tests", path=path)["status"], "path_outside_corpus")

    def test_context_lines_up_to_ten_validate(self):
        # Writers legitimately request wider context; the schema must accept
        # what the prompt encourages instead of rejecting the whole call.
        action = FindBaseExamples(query="PUBLIC", corpus="tests", context_lines=10)
        self.assertEqual(action.context_lines, 10)
        with self.assertRaises(Exception):
            FindBaseExamples(query="PUBLIC", corpus="tests", context_lines=11)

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
