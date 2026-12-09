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
