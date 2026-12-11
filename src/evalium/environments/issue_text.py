"""Present long issue reports without losing their trailing reproduction."""

ISSUE_CHARS = 12000


def present_issue(text):
    if len(text) <= ISSUE_CHARS:
        return text

    def marker(left, right):
        return f"\n\n[... {right - left} characters omitted from the middle of the issue ...]\n\n"

    # Reserve the longest possible marker for this report before picking boundaries.
    available = ISSUE_CHARS - len(marker(0, len(text)))
    head_target = 2 * available // 3
    tail_target = len(text) - (available - head_target)
    paragraphs, lines = _boundaries(text)
    head = (max((offset for offset in paragraphs if 0 < offset <= head_target), default=0)
            or max((offset for offset in lines if 0 < offset <= head_target), default=head_target))
    tail = min((offset for offset in paragraphs if tail_target <= offset < len(text)), default=len(text))
    if tail == len(text):
        tail = min((offset for offset in lines if tail_target <= offset < len(text)), default=tail_target)
    return text[:head] + marker(head, tail) + text[tail:]


def _boundaries(text):
    """Keep fenced reproductions together, even when a large log precedes them."""
    paragraphs, lines = [], []
    offset = 0
    fence = None
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        delimiter = stripped[:3]
        if fence:
            if delimiter == fence and not stripped.strip(fence[0]):
                fence = None
                paragraphs.append(offset + len(line))
        else:
            lines.append(offset)
            if stripped.startswith("#") or delimiter in {"```", "~~~"}:
                paragraphs.append(offset)
            if delimiter in {"```", "~~~"}:
                fence = delimiter
            elif not stripped:
                paragraphs.append(offset + len(line))
        offset += len(line)
    return paragraphs, lines
