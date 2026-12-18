"""Extend a single plain unittest without asking the writer to reproduce it."""
import ast

from ...artifacts import sha
from ..candidates.selection import select_candidate


def _parts(source):
    tree = ast.parse(source)
    if tree.body and isinstance(tree.body[-1], ast.If):
        guard = tree.body.pop()
        if ast.unparse(guard) != "if __name__ == '__main__':\n    unittest.main()":
            raise ValueError("Unsupported module guard")
    *imports, cls = tree.body
    if not isinstance(cls, ast.ClassDef) or cls.decorator_list or cls.keywords or cls.type_params:
        raise ValueError("Expected a plain test class")
    if [ast.unparse(base) for base in cls.bases] != ["unittest.TestCase"]:
        raise ValueError("Expected unittest.TestCase")
    for node in imports:
        if not isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.ImportFrom) and (node.module == "__future__" or node.level)
        ) or any(alias.name == "*" for alias in node.names):
            raise ValueError("Expected simple imports")
    method, = cls.body
    if (not isinstance(method, ast.FunctionDef) or not method.name.startswith("test")
            or method.decorator_list or method.type_params or ast.unparse(method.args) != "self"):
        raise ValueError("Expected one undecorated test method")
    if any(isinstance(n, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom))
           or isinstance(n, ast.Name) and n.id == cls.name for n in ast.walk(method)):
        raise ValueError("Unsupported test scope")
    return tree, imports, cls, method


def supports_extension(source):
    try:
        _parts(source)
    except (ValueError, SyntaxError, RecursionError):
        return False
    return True


def extend_scenario(draft, addition):
    """Keep the original body in a helper so early returns cannot skip the new case."""
    tree, _, cls, original = _parts(draft)
    _, imports, _, extra = _parts(addition)
    if not any(isinstance(n, ast.Assert) or (
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr.startswith("assert") and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "self"
    ) for n in ast.walk(extra)):
        raise ValueError("Additional scenario has no explicit check")
    if [ast.dump(n) for n in original.body] == [ast.dump(n) for n in extra.body]:
        raise ValueError("Repeated scenario")
    # Keep both bodies inside the one method exported to blind reviewers.
    # Nested functions take self explicitly so that local assignments stay local.
    reserved = {"_original_scenario", "_extra_scenario"}
    if any(isinstance(n, ast.Name) and n.id in reserved
           for method in (original, extra) for n in ast.walk(method)):
        raise ValueError("Scenario helper name collision")
    wrapper = ast.parse("def test_pair(self):\n    _original_scenario(self)\n    _extra_scenario(self)").body[0]
    wrapper.name, wrapper.returns = original.name, original.returns
    original.returns = None
    original.name = "_original_scenario"
    extra.name = "_extra_scenario"
    extra.returns = None
    extra.body = imports + extra.body
    wrapper.body[:0] = [original, extra]
    cls.body = [wrapper]
    result = (ast.unparse(tree) + "\n").encode()
    if len(result) > 10000 or ast.dump(ast.parse(result)) != ast.dump(tree):
        raise ValueError("Cannot safely render the extended test within the file limit")
    return result


def preservation_candidate(stage, attempts):
    """Only spend a second screen on a strict gain over a behavioral draft."""
    if len(attempts) != 2 or not attempts[0]["behavioral_candidate"]:
        return None
    draft, revision = attempts
    winner, _ = select_candidate(attempts)
    if winner is not revision:  # Strict selector keeps the draft on a tie.
        return None
    sources = []
    for row in attempts:
        source = (stage / row["artifact"]).read_bytes()
        if sha(source) != row["sha256"]:
            raise ValueError("Scenario input digest mismatch")
        sources.append(source)
    try:
        return extend_scenario(*sources)
    except (ValueError, SyntaxError, RecursionError):
        return None


def screen_preservation(reviewer):
    source = preservation_candidate(reviewer.output, reviewer.attempts)
    if source is None:
        return
    draft, revision = reviewer.attempts
    artifact = "candidate-3.py"
    (reviewer.output / artifact).write_bytes(source)
    verification = reviewer.sandbox.verify(source, repeats=2)
    reviewer.attempts.append({
        "artifact": artifact, "sha256": sha(source), "behavior": revision["behavior"],
        "preserved_from": [draft["sha256"], revision["sha256"]], **verification,
    })
    reviewer.save_screening()
