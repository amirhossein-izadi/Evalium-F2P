"""Find paired observables in public Python diff hunks without loading repository code."""

import ast
import re
from textwrap import dedent

from ...execution.sandbox import added_lines
from .counterexamples import route


def _fragments(patch, changed):
    path = start = None
    lines = []
    for raw in [*patch.splitlines(), "diff --git "]:
        if raw.startswith(("diff --git ", "@@ ")):
            if lines:
                yield path, start, lines
                lines = []
            start = None
            if raw.startswith("diff --git "):
                path = None
            elif path in changed:
                start = int(raw.split("+", 1)[1].split(",", 1)[0].split()[0])
        elif start is None and raw.startswith("+++ b/"):
            path = raw[6:]
        elif start is not None and raw.startswith((" ", "+")):
            lines.append(raw[1:])


def _outcome(statement):
    if isinstance(statement, (ast.Return, ast.Raise)):
        return "exit", ast.dump(statement)
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        return ast.dump(statement.targets[0]), ast.dump(statement.value)
    return None


def _paired(node, following):
    if isinstance(node, ast.Match):
        choices = [case.body[-1] for case in node.cases]
    elif isinstance(node, ast.If):
        choices = [node.body[-1]]
        while len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            node = node.orelse[0]
            choices.append(node.body[-1])
        if node.orelse:
            choices.append(node.orelse[-1])
        elif isinstance(node.body[-1], (ast.Return, ast.Raise)) and following:
            choices.append(following)
    else:
        return False
    seen = {}
    for statement in choices:
        outcome = _outcome(statement)
        if outcome:
            key, value = outcome
            if seen.setdefault(key, value) != value:
                return True
    return False


def _candidates(lines):
    """Prefer the entire hunk. Recover complete islands from clipped context."""
    source = dedent("\n".join(lines))
    try:
        root = ast.parse(source)
    except (ValueError, RecursionError, OverflowError):
        return
    except SyntaxError:
        # An incomplete surrounding signature or suite is common in diffs.
        for i, line in enumerate(lines):
            if not re.match(r"(if|match|return)\b", line.lstrip()):
                continue
            indent = len(line) - len(line.lstrip())
            end = i + 1
            while end < len(lines):
                rest = lines[end].lstrip()
                depth = len(lines[end]) - len(rest)
                if rest and not rest.startswith("#") and depth <= indent:
                    if depth != indent or not re.match(r"elif\b|else\s*:|[)}\]]", rest):
                        if depth == indent and re.match(r"(return|raise)\b", rest):
                            end += 1
                        break
                end += 1
            try:
                group = ast.parse(dedent("\n".join(lines[i:end]))).body
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                continue
            if group:
                yield group[0], group[1] if len(group) > 1 else None, i
    else:
        for parent in ast.walk(root):
            for _, group in ast.iter_fields(parent):
                if isinstance(group, list):
                    for index, node in enumerate(group):
                        if isinstance(node, (ast.If, ast.Match, ast.Return)):
                            yield node, group[index + 1] if index + 1 < len(group) else None, 0


def _outputs(lines):
    for node, following, offset in _candidates(lines):
        first = offset + node.lineno - 1
        try:
            paired = _paired(node, following)
        except RecursionError:
            continue
        if paired:
            end = following if isinstance(node, ast.If) and not node.orelse else node
            yield "alternative outcomes", first, offset + end.end_lineno
        elif isinstance(node, ast.Return):
            value = node.value
            if ((isinstance(value, ast.Tuple) and len(value.elts) > 1)
                    or (isinstance(value, ast.Dict) and len(value.keys) > 1)):
                yield "multiple returned fields", first, offset + node.end_lineno


def output_route(patch: str) -> dict:
    """Prefer a paired observation. Older single-line signals get a cheaper late hint."""
    decision = route(patch)
    try:
        changed = added_lines(patch)
    except ValueError:
        return dict(decision, enabled=False, focus=None, signals={})
    for path, start, lines in _fragments(patch, changed):
        targets = set(changed[path])
        for kind, first, end in _outputs(lines):
            if any(start + i in targets and lines[i].strip() and not lines[i].lstrip().startswith("#")
                   for i in range(first, end)):
                return dict(decision, enabled=True, focus={
                    "kind": kind, "path": path, "line": start + first,
                })
    return dict(decision, focus=None)


def input_strategy(focus, plan):
    """Select a fixed input heuristic without interpolating model text into instructions."""
    evidence = " ".join(plan[k] for k in ("trigger", "behavior")).lower()
    if re.search(r"\b(?:indent(?:ation|ed)?|dedent|whitespace|tabs?|spaces?)\b", evidence):
        return "input_layout"
    if focus["kind"] == "multiple returned fields":
        return "input_fields"
    if re.search(r"\b(?:limit|threshold|boundary|inclusive|exclusive|minimum|maximum)\b", evidence):
        return "input_boundary"
    return "input_branch"
