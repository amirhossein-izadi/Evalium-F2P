"""Diagnostic intervention on the failed assertion of a frozen candidate."""
import ast
from hashlib import sha256

# These unittest methods perform ordinary synchronous checks. Context managers,
# custom oracles and helper methods have different evaluation semantics.
CHECKS = frozenset({
    "assertEqual", "assertNotEqual", "assertIs", "assertIsNot", "assertTrue",
    "assertFalse", "assertIsNone", "assertIsNotNone", "assertIn", "assertNotIn",
    "assertGreater", "assertGreaterEqual", "assertLess", "assertLessEqual",
    "assertIsInstance", "assertNotIsInstance", "assertListEqual", "assertDictEqual",
})


def neutralize(source, line):
    """Replace one direct check while still evaluating its operands."""
    try:
        tree = ast.parse(source)
        source.decode("utf-8")
    except (SyntaxError, UnicodeError, ValueError):
        return None
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for part in lines:
        offsets.append(offsets[-1] + len(part))

    def span(node):
        return offsets[node.lineno - 1] + node.col_offset, offsets[node.end_lineno - 1] + node.end_col_offset

    edits = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assert, ast.Expr)) or not node.lineno <= line <= node.end_lineno:
            continue
        if isinstance(node, ast.Assert) and node.msg is None:
            start, end = span(node.test)
            replacement = b"None if (" + source[start:end] + b") else None"
            edits.append((*span(node), replacement, "assert"))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if (isinstance(func, ast.Attribute) and func.attr in CHECKS and
                    isinstance(func.value, ast.Name) and func.value.id == "self"):
                edits.append((*span(func), b"(lambda *args, **kwargs: None)", func.attr))
    if len(edits) != 1:
        return None
    start, end, replacement, kind = edits[0]
    modified = source[:start] + replacement + source[end:]
    try:
        compile(modified, "<assertion diagnostic>", "exec")
    except (SyntaxError, ValueError):
        return None
    return modified, kind


def audit_assertion(sandbox, source, score):
    if not score["behavioral_candidate"] or not score["p2p"]["passed"]:
        return {"status": "ineligible_reference"}
    before = [r for r in score["observations"] if r["revision"] == "base"]
    if not before or any(r["status"] != "assertion_failure" for r in before):
        return {"status": "exception_before_assertion"}
    sites = {r.get("assertion_line", r.get("test_line")) for r in before}
    if len(sites) != 1 or None in sites:
        return {"status": "unresolved_assertion_site"}
    line = sites.pop()
    edit = neutralize(source, line)
    if edit is None:
        return {"status": "unsupported_assertion", "line": line}
    modified, kind = edit
    observations = [sandbox.observe(side, modified) for _ in range(2) for side in ("base", "head")]
    expected_test = before[0]["test"]
    status = "inconclusive"
    if all(r.get("test") == expected_test for r in observations):
        heads = [r for r in observations if r["revision"] == "head"]
        bases = [r for r in observations if r["revision"] == "base"]
        if all(r["status"] == "passed" for r in heads):
            if all(r["status"] == "passed" for r in bases):
                status = "base_passes_without_check"
            elif all(r["status"] == "assertion_failure" and r.get("in_test_body") for r in bases):
                signatures = {(r.get("test_line"), r.get("exception"), r.get("detail", "").splitlines()[-1])
                              for r in bases if r.get("detail", "").splitlines()}
                if len(signatures) == 1 and all(r.get("detail", "").splitlines() for r in bases):
                    status = "base_still_fails_assertion"
    return {"status": status, "line": line, "check": kind, "candidate_sha256": sha256(source).hexdigest(),
            "diagnostic_sha256": sha256(modified).hexdigest(), "observations": observations}
