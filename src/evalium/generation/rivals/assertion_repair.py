"""Remove a reproducibly broken addition without inventing a new oracle."""

import ast
from dataclasses import dataclass

from ...artifacts import sha
from ...execution.sandbox import failure_signature

MAX_REPAIRS = 2


@dataclass(frozen=True)
class Repair:
    source: bytes
    evidence: dict


def _failure_line(observations):
    heads = [r for r in observations if r["revision"] == "head"]
    if len(heads) != 2 or any(
        not r.get("in_test_body") or not r.get("test") or not r.get("failure_fingerprint")
        or r.get("exception") not in {"AssertionError", "ValueError", "TypeError", "AttributeError", "IndexError", "KeyError"}
        or r.get("status") not in {"assertion_failure", "error"} or r.get("subtest_failure_digest")
        for r in heads
    ):
        return None
    if heads[0]["status"] != heads[1]["status"] or failure_signature(heads[0]) != failure_signature(heads[1]):
        return None
    return heads[0].get("test_line")


def _split(source):
    tree = ast.parse(source.decode("utf8"))
    tests = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    if len(tests) != 1:
        return None
    method = tests[0]
    body, method.body = method.body, []
    # Allow additional explicit imported names, but never a changed binding.
    imports = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    return None
                imports.add((node.level, node.module, alias.name, alias.asname))
    tree.body = [n for n in tree.body if not isinstance(n, ast.ImportFrom)]
    return ast.dump(tree), imports, body


def _assertion(node):
    if isinstance(node, ast.Assert):
        return True
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    fn = node.value.func
    return (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name)
            and fn.value.id == "self" and fn.attr.startswith("assert"))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _removal(added, line, bound):
    """Only straight-line fresh locals and checks. Reject ambiguous dependency graphs."""
    dropped, removed, retained_checks = set(), [], 0
    for node in added:
        if any(isinstance(n, (ast.NamedExpr, ast.Lambda, ast.comprehension)) for n in ast.walk(node)):
            return
        remove = node.lineno <= line <= node.end_lineno or bool(_names(node) & dropped)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in bound or name in _names(node.value):
                return
            bound.add(name)
            if remove:
                dropped.add(name)
        elif _assertion(node):
            retained_checks += int(not remove)
        else:
            return
        if remove:
            removed.append(node)
    if retained_checks and any(n.lineno <= line <= n.end_lineno for n in removed):
        return removed


def _additions(original, revised):
    """Retain all statements in order. Interleaved checks may not rebind any locals."""
    prior = list(map(ast.dump, original))
    index, added = 0, []
    for node in revised:
        if index == len(prior):
            added.append(node)
        elif ast.dump(node) == prior[index]:
            index += 1
        elif _assertion(node) and ast.dump(node) not in prior:
            added.append(node)
        else:
            return None
    return added if index == len(prior) else None


def propose(incumbent, revision, observations):
    """Require an intact incumbent. No hidden evidence is accepted."""
    line = _failure_line(observations)
    if type(line) is not int or line <= 0:
        return None
    try:
        old, new = _split(incumbent), _split(revision)
        if not old or not new or old[0] != new[0] or not old[1] <= new[1]:
            return None
        bound = _names(ast.parse(incumbent))
        extras = [alias or name for _, _, name, alias in new[1] - old[1]]
        if bound.intersection(extras) or len(extras) != len(set(extras)):
            return None
        added = _additions(old[2], new[2])
        if not added:
            return None
        removed = _removal(added, line, bound | set(extras))
        if not removed:
            return None
        lines = revision.splitlines(keepends=True)
        for node in removed:
            if (lines[node.lineno - 1][:node.col_offset].strip()
                    or lines[node.end_lineno - 1][node.end_col_offset:].strip().split(b"#", 1)[0].strip()):
                return None
            for index in range(node.lineno - 1, node.end_lineno):
                lines[index] = b""
        source = b"".join(lines)
        compile(source, "candidate.py", "exec", dont_inherit=True)
        check = _split(source)
        if not check or check[:2] != new[:2] or list(map(ast.dump, check[2])) != [
            ast.dump(node) for node in new[2] if node not in removed
        ]:
            return None
    except (SyntaxError, UnicodeError, RecursionError, ValueError, IndexError):
        return None
    return Repair(source, {
        "incumbent_sha256": sha(incumbent), "revision_sha256": sha(revision),
        "head_failure_line": line, "removed_lines": [[n.lineno, n.end_lineno] for n in removed],
    })


def verify_repair(stage, incumbent, previous, screen, count):
    """Reconstruct a synthetic row from the exact previous submission and head evidence."""
    from ...execution.sandbox import reference_verdict

    if previous is None or count > MAX_REPAIRS or screen["artifact"] != f"repair-{count}.py":
        raise ValueError("Invalid repair order")
    if not incumbent["reference_eligible"] or "accepted" not in incumbent["outcomes"].values():
        raise ValueError("No eligible incumbent or public gap")
    result = propose((stage / incumbent["artifact"]).read_bytes(),
                     (stage / previous["artifact"]).read_bytes(), previous["observations"])
    if (not result or result.evidence != screen["assertion_repair"]
            or result.source != (stage / screen["artifact"]).read_bytes()
            or previous["behavior"] != screen["behavior"]):
        raise ValueError("Cannot reproduce isolated assertion repair")
    observations = screen["observations"]
    if ([r["revision"] for r in observations] != ["base", "head"] * 2
            or reference_verdict(observations, None)["behavioral_candidate"] is not screen["behavioral_candidate"]):
        raise ValueError("Invalid repair screening evidence")
