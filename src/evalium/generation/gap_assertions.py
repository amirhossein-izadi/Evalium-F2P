"""Turn a surviving edit into an input contrast and verify the added check."""

import ast
import builtins
from difflib import SequenceMatcher

from .assertion_repair import _assertion, _names, _split

GUIDANCE = """Pick a surviving edit only if the issue supports a distinguishing case.
Trace the fixed and edited expressions on one concrete input. For a boundary try
equality, for a missing category vary just that category. An edit may be equivalent.
Keep the test and imports intact. Append a fresh API call and one direct assertion
inside the same method, using fresh locals. Assert the weakest issue-backed property.
Do not copy output from a run or inspect source. If no justified case exists, stop."""


def edit_contrast(source, rival):
    """Present only the changed lines, disclosing any oversized block."""
    fixed, changed = source.splitlines(), rival.content.splitlines()
    index = rival.line - 1
    if len(fixed) == len(changed) and fixed[:index] == changed[:index] and fixed[index+1:] == changed[index+1:]:
        parts = [("replace", index, index+1, index, index+1)]
    else:
        parts = SequenceMatcher(None, fixed, changed).get_opcodes()
    spans = [(a, b, c, d) for tag, a, b, c, d in parts if tag != "equal"]
    blocks = []
    for a, b, c, d in spans:
        left, right = b"\n".join(fixed[a:b]), b"\n".join(changed[c:d])
        if len(left) + len(right) > 1600 or len(blocks) >= 3:
            return {"omitted_blocks": len(spans), "read_source_line": rival.line}
        blocks.append({"line": a+1, "fixed": left.decode("utf8"), "edit": right.decode("utf8")})
    return {"contrast": blocks}


def _preserved_imports(original, revised, additions):
    """Allow new public names on existing import lines, never a rebinding or new module."""
    if len(original.body) != len(revised.body):
        return False
    bound = _names(original) | set(vars(builtins))
    for node in ast.walk(original):
        if isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
    used = set().union(*(_names(stmt) for stmt in additions))
    for old, new in zip(original.body, revised.body, strict=True):
        if not isinstance(old, ast.ImportFrom):
            if isinstance(new, ast.ImportFrom):
                return False
            continue
        if not isinstance(new, ast.ImportFrom) or (new.level, new.module) != (old.level, old.module):
            return False
        i = 0
        for alias in new.names:
            if i < len(old.names) and ast.dump(alias) == ast.dump(old.names[i]):
                i += 1
            elif (alias.asname or alias.name.startswith("_") or alias.name in bound
                  or alias.name not in used or new.module == "__future__"):
                return False
            else:
                bound.add(alias.name)
        if i != len(old.names):
            return False
    return True


def _conditional_binding(stmt, bound):
    """Accept an if/else equivalent to a single fresh conditional assignment."""
    if len(stmt.body) != 1 or len(stmt.orelse) != 1:
        return None
    targets = set()
    for branch in (stmt.body[0], stmt.orelse[0]):
        if not (isinstance(branch, ast.Assign) and len(branch.targets) == 1
                and isinstance(branch.targets[0], ast.Name)):
            return None
        targets.add(branch.targets[0].id)
    if len(targets) != 1:
        return None
    target, = targets
    if target in bound or any(isinstance(n, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom))
                              or (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == target)
                              for n in ast.walk(stmt)):
        return None
    return target


def _fixture_base(stmt):
    """Only reuse a data-only fixture pattern already executed in the original method."""
    if (not isinstance(stmt, ast.ClassDef) or stmt.decorator_list or len(stmt.bases) != 1
            or stmt.keywords or getattr(stmt, "type_params", ())):
        return None
    base = stmt.bases[0]
    if not isinstance(base, ast.Name) and not (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)):
        return None
    fields = set()
    for field in stmt.body:
        if (not isinstance(field, ast.Assign) or len(field.targets) != 1
                or not isinstance(field.targets[0], ast.Name)):
            return None
        key = field.targets[0].id
        values = field.value.elts if isinstance(field.value, ast.Tuple) else [field.value]
        if key.startswith("_") or key in fields or not values or not all(isinstance(v, ast.Constant) for v in values):
            return None
        fields.add(key)
    return ast.dump(base)


def _new_checks(before, after, *, allow_fixtures=False):
    old, new = _split(before), _split(after)
    if not old or not new or old[0] != new[0]:
        return set()
    prefix = len(old[2])
    if list(map(ast.dump, old[2])) != list(map(ast.dump, new[2][:prefix])):
        return set()
    original = ast.parse(before)
    if not _preserved_imports(original, ast.parse(after), new[2][prefix:]):
        return set()
    bound = _names(original) | {alias or name for _, _, name, alias in new[1]}
    fixture_bases = {base for stmt in old[2] if (base := _fixture_base(stmt))} if allow_fixtures else set()
    if fixture_bases:
        bound.update(vars(builtins))
        bound.update(n.arg for n in ast.walk(original) if isinstance(n, ast.arg))
        bound.update(n.name for n in ast.walk(original) if isinstance(n, (ast.ClassDef, ast.FunctionDef)))
    fixtures = set()
    checks = set()
    computed = set()
    for stmt in new[2][prefix:]:
        if any(isinstance(n, (ast.NamedExpr, ast.Lambda, ast.comprehension)) for n in ast.walk(stmt)):
            return set()
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in bound or name in _names(stmt.value):
                return set()
            bound.add(name)
            if computed & _names(stmt.value) or any(isinstance(n, ast.Call) for n in ast.walk(stmt.value)):
                computed.add(name)
        elif isinstance(stmt, ast.ClassDef):
            if _fixture_base(stmt) not in fixture_bases or stmt.name in bound:
                return set()
            fixtures.add(stmt.name)
            bound.add(stmt.name)
        elif isinstance(stmt, ast.If):
            target = _conditional_binding(stmt, bound)
            if not target:
                return set()
            bound.add(target)
        elif _assertion(stmt):
            exprs = [stmt.test] if isinstance(stmt, ast.Assert) else stmt.value.args
            if fixtures and not any(
                isinstance(n, ast.Call) and fixtures.intersection(_names(n)) for e in exprs for n in ast.walk(e)
            ):
                continue
            if any(computed & _names(e) or any(isinstance(n, ast.Call) for n in ast.walk(e)) for e in exprs):
                checks.update(range(stmt.lineno, stmt.end_lineno+1))
        else:
            return set()
    return checks


def verify_gain(decision, directory, incumbent, trial, *, allow_fixtures=False):
    """Credit only a repeatable rejection at a new check, never at an old setup line."""
    if decision["reason"] != "new_detection_without_loss":
        return decision
    try:
        lines = _new_checks((directory / incumbent["artifact"]).read_bytes(),
                            (directory / trial["artifact"]).read_bytes(), allow_fixtures=allow_fixtures)
    except (SyntaxError, ValueError, RecursionError, UnicodeError):
        lines = set()
    evidence = {}
    for key in decision["gained"]:
        runs = trial["observations"][key]
        if (len(runs) != 2 or not lines or runs[0].get("test_line") != runs[1].get("test_line")
                or any(type(r.get("test_line")) is not int or r["test_line"] not in lines for r in runs)):
            return {**decision, "promoted": False, "reason": "unverified_added_assertion"}
        evidence[key] = [r["test_line"] for r in runs]
    return {**decision, "assertion_lines": evidence}
