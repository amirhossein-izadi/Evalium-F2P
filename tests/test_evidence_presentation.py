import json

import pytest

from evalium.developer_selectors import _failure_detail
from evalium.environments.issue_text import ISSUE_CHARS, present_issue
from evalium.failure_paths import failure_fingerprint
from evalium.generation.tools.base_examples import BaseExamples, FindBaseExamples
from evalium.generation.tools.pagination import SOURCE_PAGE_CHARS
from evalium.generation.tools.source import InspectSource, InspectSourceReader, ReadSource, SourceReader


@pytest.fixture(params=["legacy", "grounded"])
def reader(tmp_path, request):
    root = tmp_path.resolve()
    file = root / "sample.py"
    if request.param == "grounded":
        read = InspectSourceReader(root, root, ["sample.py"], ["sample.py"])
        return file, lambda **args: read(InspectSource(path=file.name, **args)).payload
    read = SourceReader(root, [file.name])
    return file, lambda **args: read(ReadSource(path=file.name, **args)).payload


def _page(text):
    rows = text.splitlines()
    metadata = json.loads(rows.pop()) if rows[-1].startswith("{") else {}
    if rows and rows[0].startswith(("base ", "head ")):
        rows.pop(0)
    return rows, metadata


def test_whole_lines_page_without_losing_code(reader):
    file, read = reader
    source = [f"label_{n} = " + repr("λ" * 170) + "  " for n in range(78)]
    source[1] = "statement = " + repr("x" * 600)
    file.write_text("\n".join(source) + "\n", encoding="utf-8")
    start, restored = 1, []
    while start:
        text = read(start=start)
        assert len(text) <= SOURCE_PAGE_CHARS
        rows, metadata = _page(text)
        restored.extend(rows)
        start = metadata.get("next_start")
    assert restored == [f"{n}: {line}" for n, line in enumerate(source, 1)]
    assert _page(read(start=len(source) + 1))[1]["eof"]


def test_long_line_continues_at_exact_character_offsets(reader):
    file, read = reader
    line = "abcλλ" * 6000
    file.write_text("before\n" + line + "\nafter\n", encoding="utf-8")
    rows, metadata = _page(read())
    assert rows == ["1: before"]
    assert metadata["next_start"] == 2
    column, restored = 1, []
    while column is not None:
        text = read(start=2, column=column)
        assert len(text) <= SOURCE_PAGE_CHARS
        rows, metadata = _page(text)
        window = metadata["column_window"]
        assert window["start_column"] == column
        restored.append(rows[0].split("] ", 1)[1])
        column = metadata.get("next_column")
    assert "".join(restored) == line
    assert metadata["next_start"] == 3
    assert _page(read(start=3))[0] == ["3: after"]


def test_long_symbol_has_exact_pointer_instead_of_partial_signature(tmp_path):
    root = tmp_path.resolve()
    path = root / "api.py"
    args = ", ".join(f"parameter_{index}=None" for index in range(90))
    def_line = f"def method({args}):"
    path.write_text(def_line + "\n    return 1\n")
    reader = InspectSourceReader(root, root, [path.name], [path.name])
    match = json.loads(reader(InspectSource(symbol="api.method")).payload)["matches"][0]
    assert match["signature"] is None
    assert match["signature_truncated"]
    assert match["path"] == path.name
    assert match["source"].splitlines() == [def_line, "    return 1"]
    path.write_text("def method():\n    result = " + repr("x" * 3000) + "\n    return result\n")
    reader = InspectSourceReader(root, root, [path.name], [path.name])
    match = json.loads(reader(InspectSource(symbol="api.method")).payload)["matches"][0]
    assert match["source"] == "def method():"
    assert match["next_start"] == 2


def test_base_search_exposes_window_and_keeps_whole_nearby_lines(tmp_path):
    (tmp_path / "README.md").write_text("large = " + "x" * 5000 + "\n" +
                                        "foo" * 90 + "needle\ntrailing setup\n")
    tool = BaseExamples(tmp_path)
    match, = json.loads(tool(FindBaseExamples(query="needle", corpus="docs")).payload)["matches"]
    assert match["start_line"] == 2
    assert match["omitted_context_lines"] == 1
    assert match["match_line_chars"] > 160
    assert match["lines"][0].endswith("needle")
    assert match["lines"][1] == "trailing setup"


def test_long_issue_keeps_complete_reproduction_after_fenced_log():
    fence = chr(96) * 3
    prefix = "# Regression\r\n\r\nObserved failure\r\n\r\n"
    log = fence + "\r\n" + "log output\r\n" * 2100 + fence + "\r\n"
    suffix = "\r\n## Reproduction\r\n\r\n" + fence + "python\r\nassert broken() == 1\r\n" + fence
    result = present_issue(prefix + log + suffix)
    assert len(result) <= ISSUE_CHARS
    assert result.startswith("# Regression")
    assert result.endswith(suffix.lstrip("\r\n"))
    assert result.count(fence) == 2
    assert "characters omitted from the middle" in result
    assert present_issue("x" * ISSUE_CHARS) == "x" * ISSUE_CHARS


def test_django_fingerprint_uses_multiline_message_before_clipping():
    trace = ('Traceback (most recent call last):\n'
             '  File "/repo/tests/http/tests.py", line 30, in test_example\n'
             '    self.fail(reason)\nAssertionError: ')
    ending = "\nAssertionError: quoted text\n" + "x" * 3600
    left = _failure_detail("http.tests.RequestTests.test_example", trace + "left" + ending)
    right = _failure_detail("http.tests.RequestTests.test_example", trace + "right" + ending)
    assert left["detail"] == right["detail"]
    assert left["failure_fingerprint"] == failure_fingerprint("left" + ending)
    assert left["failure_fingerprint"] != right["failure_fingerprint"]
