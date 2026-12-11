"""Present long issue reports without losing their trailing reproduction."""

import re

ISSUE_CHARS = 12000
_FENCE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


def present_issue(text):
    if len(text) <= ISSUE_CHARS:
        return text

    def marker(left, right):
        return f"\n\n[... {right - left} characters omitted from the middle of the issue ...]\n\n"

    # Reserve the longest possible marker for this report before picking boundaries.
    available = ISSUE_CHARS - len(marker(0, len(text)))
    head_budget = 2 * available // 3
    boundaries = _boundaries(text)
    head, close = _cut(boundaries, len(text), head_budget)
    tail, reopen = _cut(boundaries, len(text), available - head_budget, tail=True)
    return text[:head] + close + marker(head, tail) + reopen + text[tail:]


def _boundaries(text):
    """Record line boundaries, paragraph starts, and the enclosing Markdown fence."""
    boundaries = []
    offset = 0
    fence = None
    paragraph_start = True
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        delimiter = _FENCE.match(line.rstrip("\r\n"))
        paragraph = not fence and (paragraph_start or stripped.startswith("#") or delimiter is not None)
        boundaries.append((offset, fence, paragraph))
        paragraph_start = not stripped
        if delimiter:
            token, rest = delimiter.groups()
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                fence = None
                paragraph_start = True
        offset += len(line)
    boundaries.append((len(text), None, True))
    return boundaries


def _cut(boundaries, length, budget, *, tail=False):
    """Prefer nearby clean boundaries, filling at least seven eighths when possible."""
    def bridge(fence):
        if not fence:
            return ""
        return fence + "\n" if tail else "\n" + fence

    floor = budget - budget // 8
    target = length - budget if tail else budget
    best = (3, 0, length if tail else 0, "")
    for offset, fence, paragraph in boundaries:
        kept = length - offset if tail else offset
        if kept + (len(fence) + 1 if fence else 0) <= budget:
            tier = 0 if paragraph else 1 if not fence else 2
            best = min(best, (tier if kept >= floor else 3, -kept, offset, fence or ""))
    tier, _, offset, fence = best
    if tier < 3:
        return offset, bridge(fence)

    # A single long line can cover the entire neighborhood of the target.
    # If cutting inside a fence, keep the omission marker outside the code block.
    index = next(index for index in range(len(boundaries) - 2, -1, -1) if boundaries[index][0] <= target)
    line_start, line_fence, _ = boundaries[index]
    raw_padding = bridge(line_fence)
    raw_offset = target + len(raw_padding) if tail else target - len(raw_padding)
    if line_start <= raw_offset < boundaries[index + 1][0] and len(raw_padding) < budget:
        return raw_offset, raw_padding
    return offset, bridge(fence)
