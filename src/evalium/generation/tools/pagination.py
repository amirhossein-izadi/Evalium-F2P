"""Render source pages without hiding gaps or cutting ordinary lines."""

from dataclasses import dataclass
from itertools import islice
import json

SOURCE_PAGE_CHARS = 9000
# Only file reads may expand when the writer asks for more context.
MAX_FILE_PAGE_LINES = 500
MAX_FILE_PAGE_CHARS = 24_000
DEFAULT_PAGE_LINES = 100
SOURCE_PAGE_LINES = 200
LINE_REQUEST = f"Requested lines. Each page returns up to {SOURCE_PAGE_LINES} lines. Continue at next_start when present."
EXCERPT_CHARS = 2400


@dataclass(frozen=True)
class _SourceLine:
    text: str
    chars: int | None


def _with_footer(text, metadata):
    footer = json.dumps(metadata, separators=(",", ":"))
    return text + "\n" + footer if text else footer


def read_rows(stream, start, count):
    """Read numbered physical lines and one lookahead, preserving line content."""
    return [line.removesuffix("\n") for line in islice(stream, start - 1, start + count)]


def _read_line(stream, *, offset=0, keep=None):
    """Skip one line, or read only enough of it to fill the requested window."""
    pieces = []
    length = 0
    stop = offset + keep if keep is not None else None
    while True:
        read_size = SOURCE_PAGE_CHARS if stop is None else min(SOURCE_PAGE_CHARS, stop - length + 1)
        chunk = stream.readline(read_size)
        if not chunk:
            break
        text = chunk.removesuffix("\n")
        if keep and length + len(text) > offset:
            start = max(0, offset - length)
            piece = text[start:start + keep]
            pieces.append(piece)
            keep -= len(piece)
        length += len(text)
        if chunk.endswith("\n"):
            return _SourceLine("".join(pieces), length)
        if stop is not None and length > stop:
            return _SourceLine("".join(pieces), None)
    return _SourceLine("".join(pieces), length) if length else None


def read_selected_lines(stream, numbers, *, max_chars):
    """Yield requested physical lines, using None for an oversized line."""
    for number in range(1, max(numbers, default=0) + 1):
        wanted = number in numbers
        line = _read_line(stream, keep=max_chars if wanted else None)
        if line is None:
            return
        if not wanted:
            continue
        if line.chars is None:
            _read_line(stream)  # Finish skipping the oversized line before reading the next one.
            yield number, None
        else:
            yield number, line.text


def read_file_page(stream, *, start, count, column=1, header=""):
    """Scale the response allowance, independently of the size of the source file."""
    requested = min(count, MAX_FILE_PAGE_LINES)
    budget = max(SOURCE_PAGE_CHARS, MAX_FILE_PAGE_CHARS * requested // MAX_FILE_PAGE_LINES)
    return read_source_page(stream, start=start, count=count, column=column, header=header,
                            max_lines=MAX_FILE_PAGE_LINES, budget=budget)


def read_source_page(stream, *, start, count, column=1, header="",
                     max_lines=SOURCE_PAGE_LINES, budget=SOURCE_PAGE_CHARS):
    """Read a page from a file without retaining oversized lines or their prefixes."""
    paged = count > max_lines
    count = min(count, max_lines)
    rows = []
    remaining = budget - len(header)
    for _ in range(start - 1):
        if _read_line(stream) is None:
            return source_page([], start=start, count=count, header=header)
    requested = 1 if column > 1 else count
    for index in range(requested):
        overhead = len(f"{start + index}: ") + bool(rows)
        line = _read_line(stream, offset=column - 1 if index == 0 else 0, keep=max(0, remaining - overhead))
        if line is None:
            break
        rows.append(line)
        if line.chars is None:
            break
        remaining -= len(line.text) + overhead
    if len(rows) == requested and rows[-1].chars is not None and stream.read(1):
        rows.append(_SourceLine("", None))
    return _render_page(rows, start=start, count=count, column=column, header=header,
                        budget=budget, show_next=paged)


def source_page(rows, *, start, count, column=1, header="", budget=SOURCE_PAGE_CHARS, show_next=False):
    windows = [_SourceLine(line[column - 1:] if index == 0 else line, len(line))
               for index, line in enumerate(rows)]
    return _render_page(windows, start=start, count=count, column=column, header=header,
                        budget=budget, show_next=show_next)


def _render_page(rows, *, start, count, column, header, budget, show_next):
    requested = rows[:count]
    if not requested:
        return _with_footer(header.rstrip("\n"), {"eof": True, "requested_start": start})
    if column > 1:
        return _column_page(rows, start=start, column=column, header=header, budget=budget)

    numbered = [f"{number}: {line.text}" for number, line in enumerate(requested, start)]
    all_whole = all(len(line.text) == line.chars for line in requested)
    complete = header + "\n".join(numbered)
    if show_next and len(rows) > count:
        complete = _with_footer(complete, {"next_start": start + count})
    if all_whole and len(complete) <= budget:
        return complete

    shown = []
    best = None
    for row, line in zip(requested, numbered):
        if len(row.text) != row.chars:
            break
        shown.append(line)
        next_start = start + len(shown)
        more_lines_unknown = len(requested) < count and requested[-1].chars is None
        metadata = {
            "truncated": True, "start_line": start, "end_line": next_start - 1,
            "next_start": next_start, "elided_lines": None if more_lines_unknown else len(requested) - len(shown),
        }
        if more_lines_unknown:
            metadata["requested_end"] = start + count - 1
        partial = _with_footer(header + "\n".join(shown), metadata)
        if len(partial) > budget:
            break
        best = partial
    if best is not None:
        return best
    return _column_page(rows, start=start, column=1, header=header, budget=budget)


def _column_page(rows, *, start, column, header, budget):
    line = rows[0]
    if line.chars is not None and column > line.chars:
        return _with_footer(header.rstrip("\n"), {
            "status": "column_outside_line", "line": start, "line_chars": line.chars,
            **({"next_start": start + 1} if len(rows) > 1 else {"eof": True}),
        })
    size = min(len(line.text), budget)
    while size >= 0:
        end = column + size - 1
        has_more = line.chars is None or end < line.chars
        metadata = {
            "truncated": has_more or len(rows) > 1 or column > 1,
            "column_window": {
                "line": start, "start_column": column, "end_column": end, "line_chars": line.chars,
            },
        }
        if has_more:
            metadata.update(next_start=start, next_column=end + 1)
            if line.chars is not None:
                metadata["elided_chars_on_line"] = line.chars - end
        elif len(rows) > 1:
            metadata["next_start"] = start + 1
        else:
            metadata["eof"] = True
        excerpt = line.text[:size]
        total = f" of {line.chars}" if line.chars is not None else ""
        page = _with_footer(header + f"{start}: [chars {column}-{end}{total}] " + excerpt, metadata)
        overflow = len(page) - budget
        if overflow <= 0 and (size or not has_more):
            return page
        size -= max(1, overflow)
    return "Source header exceeds the page budget."


def source_excerpt(rows, *, start, count, end_line):
    """Show bounded source with a whole-line or same-line continuation."""
    shown, continuation = _line_excerpt(rows[:count], start, end_line, EXCERPT_CHARS, separator=1)
    return {
        "source": "\n".join(shown),
        "source_start_line": start,
        "source_end_line_shown": start + len(shown) - 1 if shown else None,
        "source_truncated": bool(continuation),
        **continuation,
    }


def _line_excerpt(rows, start, end, budget, *, separator=0):
    shown = []
    for line in rows:
        needed = len(line) + (separator if shown else 0)
        if needed > budget:
            if not shown:
                return [line[:budget]], {
                    "next_start": start, "next_column": budget + 1,
                    "column_window": {"line": start, "start_column": 1,
                                      "end_column": budget, "line_chars": len(line)},
                }
            break
        shown.append(line)
        budget -= needed
    next_start = start + len(shown)
    return shown, {"next_start": next_start} if next_start <= end else {}


def block_lines(lines, first, last, *, max_lines, width):
    """Preserve the visible prefix of a fixture, setup, or invocation citation."""
    count = min(max_lines, last - first + 1)
    shown, continuation = _line_excerpt(lines[first - 1:first - 1 + count], first, last, count * width)
    result = {"lines": shown, **continuation}
    if omitted := last - first + 1 - len(shown):
        result["omitted_lines"] = omitted
    return result
