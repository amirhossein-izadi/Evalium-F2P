"""Render source pages without hiding gaps or cutting ordinary lines."""

from itertools import islice
import json

SOURCE_PAGE_CHARS = 9000
EXCERPT_CHARS = 2400


def _with_footer(text, metadata):
    footer = json.dumps(metadata, separators=(",", ":"))
    return text + "\n" + footer if text else footer


def read_rows(stream, start, count):
    """Read numbered physical lines and one lookahead, preserving line content."""
    return [line.removesuffix("\n") for line in islice(stream, start - 1, start + count)]


def source_page(rows, *, start, count, column=1, header="", budget=SOURCE_PAGE_CHARS, show_next=False):
    requested = rows[:count]
    if not requested:
        return _with_footer(header.rstrip("\n"), {"eof": True, "requested_start": start})
    if column > 1:
        return _column_page(rows, start=start, column=column, header=header, budget=budget)

    numbered = [f"{number}: {line}" for number, line in enumerate(requested, start)]
    complete = header + "\n".join(numbered)
    if show_next and len(rows) > count:
        complete = _with_footer(complete, {"next_start": start + count})
    if len(complete) <= budget:
        return complete

    shown = []
    best = None
    for line in numbered:
        shown.append(line)
        next_start = start + len(shown)
        partial = _with_footer(header + "\n".join(shown), {
            "truncated": True, "start_line": start, "end_line": next_start - 1,
            "next_start": next_start, "elided_lines": len(requested) - len(shown),
        })
        if len(partial) > budget:
            break
        best = partial
    if best is not None:
        return best
    return _column_page(rows, start=start, column=1, header=header, budget=budget)


def _column_page(rows, *, start, column, header, budget):
    line = rows[0]
    if column > len(line) + 1:
        return _with_footer(header.rstrip("\n"), {
            "status": "column_outside_line", "line": start, "line_chars": len(line),
        })
    size = min(len(line) - column + 1, budget)
    while size >= 0:
        end = column + size - 1
        has_more = end < len(line)
        metadata = {
            "truncated": has_more or len(rows) > 1 or column > 1,
            "column_window": {
                "line": start, "start_column": column, "end_column": end, "line_chars": len(line),
            },
        }
        if has_more:
            metadata.update(next_start=start, next_column=end + 1, elided_chars_on_line=len(line) - end)
        elif len(rows) > 1:
            metadata["next_start"] = start + 1
        else:
            metadata["eof"] = True
        excerpt = line[column - 1:end]
        page = _with_footer(header + f"{start}: [chars {column}-{end} of {len(line)}] " + excerpt, metadata)
        overflow = len(page) - budget
        if overflow <= 0 and (size or not has_more):
            return page
        size -= max(1, overflow)
    return "Source header exceeds the page budget."


def source_excerpt(rows, *, start, count, end_line):
    """Show whole lines from a named definition, with coordinates for the rest."""
    shown = []
    used = 0
    for line in rows[:count]:
        length = len(line) + bool(shown)
        if used + length > EXCERPT_CHARS:
            break
        used += length
        shown.append(line)
    next_line = start + len(shown)
    result = {
        "source": "\n".join(shown),
        "source_start_line": start,
        "source_end_line_shown": next_line - 1 if shown else None,
        "source_truncated": next_line <= end_line,
    }
    if result["source_truncated"]:
        result["next_start"] = next_line
    return result


def block_lines(lines, first, last, *, max_lines, width):
    """Keep a complete cited block within the previous excerpt budget."""
    size = last - first + 1
    if size <= max_lines:
        block = lines[first - 1:last]
        if sum(map(len, block)) <= size * width:
            return {"lines": block}
    return {"lines": [], "omitted_lines": size}
