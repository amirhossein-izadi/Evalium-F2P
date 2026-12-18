"""Place already-registered coverage targets next to exact production source."""

from collections import defaultdict
from pathlib import Path

from ..tools.pagination import EXCERPT_CHARS, read_selected_lines
from ..tools.symbols import production_path

OMISSION_NOTE = (
    "Some excerpt lines are unavailable or exceed the display budget. "
    "Use read_source with revision=head and the target coordinates above for more context."
)


def coverage_context(root, changed, lines, branches):
    targets = defaultdict(set)
    for row in lines:
        targets[row["file"]].add(row["line"])
    for row in branches:
        targets[row["file"]].update((row["from"], row["to"]))

    root = Path(root).resolve()
    excerpts = {}
    omitted = False
    for relative, points in targets.items():
        if relative not in changed or not production_path(Path(relative)):
            continue
        points = {point for point in points if point > 0}
        if not points:
            continue
        wanted = {number for point in points for number in range(max(1, point - 2), point + 3)}
        path = root / relative
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                omitted = True
                continue
            with path.open(encoding="utf-8") as source:
                rows = dict(read_selected_lines(source, wanted, max_chars=EXCERPT_CHARS))
        except (OSError, RuntimeError, UnicodeError):
            omitted = True
            continue
        omitted = omitted or not points <= rows.keys()
        excerpts[relative] = (points, rows)

    # Reserve the disclosure and spend the remaining budget on target lines first.
    remaining = EXCERPT_CHARS - len(OMISSION_NOTE) - 2
    shown = defaultdict(dict)
    for target in (True, False):
        for relative, (points, rows) in excerpts.items():
            for number, line in rows.items():
                if (number in points) != target:
                    continue
                if line is None:
                    omitted = True
                    continue
                text = f"{number}{' #TO_COVER' if target else ''}: {line}"
                cost = len(text) + 1
                if not shown[relative]:
                    cost += len(f"{relative} (head)\n\n")
                if cost > remaining:
                    omitted = True
                    continue
                shown[relative][number] = text
                remaining -= cost
    blocks = [f"{relative} (head)\n" + "\n".join(lines[n] for n in sorted(lines))
              for relative, lines in shown.items() if lines]
    if omitted:
        blocks.append(OMISSION_NOTE)
    return "\n\n".join(blocks)
