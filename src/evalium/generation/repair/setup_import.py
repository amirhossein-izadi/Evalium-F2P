"""Recover a missing public child import at a reproducible module setup failure."""
import ast
import keyword
from pathlib import Path
import re

from ...artifacts import sha
from ..tools.base_examples import corpus_for

_FRAME = re.compile(r'^\s*File "/candidate.py", line (\d+), in <module>$')
_CHILD = re.compile(r"AttributeError: module '([a-zA-Z]\w*)' has no attribute '([a-zA-Z]\w*)'", re.ASCII)


def _site(observation):
    if observation["status"] != "load_error" or observation.get("exception") != "AttributeError":
        return None
    lines = (observation.get("detail") or "").strip().splitlines()
    frames = [s for s in lines if s.lstrip().startswith('File "')]
    if not frames or not (frame := _FRAME.fullmatch(frames[-1])):
        return None
    match = _CHILD.fullmatch(lines[-1])
    if match and not any(map(keyword.iskeyword, match.groups())):
        return int(frame[1]), *match.groups()


def _unambiguous(tree, line, parent, child):
    """Require an explicit binding and a setup read, never edit the test body."""
    target = next((n for n in tree.body if n.lineno == line and not n.col_offset), None)
    if not isinstance(target, (ast.If, ast.Assign, ast.Expr)):
        return False
    reads = [n for n in ast.walk(target) if isinstance(n, ast.Attribute) and n.lineno == line
             and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name)
             and n.value.id == parent and n.attr == child]
    if len(reads) != 1:
        return False
    bound = False
    for stmt in tree.body:
        if stmt is target:
            return bound
        if stmt.end_lineno >= line:
            return False
        for n in ast.walk(stmt):
            if isinstance(n, ast.alias) and (n.name == "*" or (n.asname or n.name.split(".")[0]) == parent):
                if bound or not isinstance(stmt, ast.Import) or n.asname or n.name != parent:
                    return False
                bound = True
                continue
            if getattr(n, "name", None) == parent or getattr(n, "rest", None) == parent:
                return False
            if isinstance(n, (ast.Name, ast.Attribute)) and not isinstance(n.ctx, ast.Load):
                if ast.unparse(n) in (parent, parent + "." + child):
                    return False
    return False


def proposal(stage, row):
    observations = row["observations"]
    if sorted(o["revision"] for o in observations) != ["base", "base", "head", "head"]:
        return None
    sites = {_site(o) for o in observations}
    if len(sites) != 1 or None in sites:
        return None
    if len({o.get("failure_fingerprint") for o in observations}) != 1:
        return None
    line, parent, child = sites.pop()
    source = (stage / row["artifact"]).read_bytes()
    if sha(source) != row["sha256"]:
        raise ValueError("setup source digest mismatch")
    try:
        text = source.decode()
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    try:
        if not _unambiguous(tree, line, parent, child):
            return None
    except RecursionError:
        return None
    module = parent + "." + child
    lines = text.split("\n")
    lines.insert(line - 1, "import " + module)
    fixed = "\n".join(lines)
    if len(fixed) > 10000:
        return None
    return fixed, dict(module=module, line=line, input=row["sha256"], output=sha(fixed.encode()))


def available(case, module):
    """Only admit real, non-test modules present on both snapshots."""
    package, name = module.split(".")
    for source in (Path(package, name + ".py"), Path(package, name, "__init__.py")):
        if corpus_for(source) or package in {"test", "tests", "testing"}:
            continue
        for layout in (Path("."), Path("src")):
            if all((root / layout / p).is_file() and (root / layout / p).resolve() == root.resolve() / layout / p
                   for p in (Path(package, "__init__.py"), source) for root in (case.base, case.head)):
                return True
    return False


def try_import(reviewer, row):
    from ..tools.submission import SubmitTest

    edit = proposal(reviewer.output, row)
    if not edit:
        return None
    fixed, record = edit
    if (any(a["sha256"] == record["output"] for a in reviewer.attempts)
            or not available(reviewer.sandbox.case, record["module"])):
        return None
    reviewer.limit = len(reviewer.attempts) + 1
    reviewer(SubmitTest(source=fixed, behavior=row["behavior"]))
    if reviewer.attempts[-1] is row:
        return None
    return record
