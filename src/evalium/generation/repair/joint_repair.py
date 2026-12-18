"""Link writer-authored stimuli to checks without mining execution values."""
import ast
import json
from collections import Counter

from ...artifacts import sha
from .observable_repair import _checks


def _read(stage, row):
    data = (stage / row["artifact"]).read_bytes()
    if sha(data) != row["sha256"]:
        raise ValueError("joint repair source digest mismatch")
    try:
        tree = ast.parse(data.decode())
        methods = [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body
                   if isinstance(m, ast.FunctionDef) and m.name.startswith("test")]
        return methods[0] if len(methods) == 1 else None
    except (SyntaxError, ValueError, RecursionError):
        return None


def _sites(method):
    """Direct statements only. A loop or exception handler may skip a check."""
    if method is None:
        return
    for stmt in method.body:
        if not isinstance(stmt, (ast.Assert, ast.Expr)):
            continue
        if isinstance(stmt, ast.Expr) and not isinstance(stmt.value, ast.Call):
            continue
        checks = list(_checks(method, stmt.lineno))
        if len(checks) == 1 and checks[0][1]:
            name, args = checks[0]
            yield stmt, name, args


def _key(name, args):
    return name, tuple(ast.dump(arg) for arg in args)


def _flow(method, site, operands):
    """Backtrack unique local bindings. Never choose across ambiguous writes."""
    counts = Counter(n.id for n in ast.walk(method) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    bindings = {}
    for stmt in method.body:
        if stmt is site:
            break
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and counts[stmt.targets[0].id] == 1):
            bindings[stmt.targets[0].id] = stmt.value
    pending = list(operands)
    calls, seen = {}, set()
    while pending:
        expr = pending.pop()
        for node in ast.walk(expr):
            if isinstance(node, ast.Name) and node.id in bindings and node.id not in seen:
                bound = bindings[node.id]
                if bound.lineno < node.lineno:
                    seen.add(node.id)
                    pending.append(bound)
            if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Name, ast.Attribute)):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name.startswith("_") or name in {"len", "repr", "str", "type", "bool", "list", "tuple", "set", "sorted"}:
                continue
            calls[node.lineno] = bool(node.args or node.keywords) or calls.get(node.lineno, False)
    return calls


def joint_hint(stage, original, current, hint, *, evidence=None):
    """With fixed joint evidence, never substitute an unrelated assertion."""
    if evidence and evidence["kind"] == "variable_assertion":
        # Stabilization uses its verified failure site, not a guessed call.
        return None
    method = _read(stage, current)
    checks = list(_sites(method))
    if not checks and original["sha256"] == current["sha256"]:
        return None
    line = hint["line"] if hint else None
    sites = [entry for entry in checks if line and entry[0].lineno <= line <= entry[0].end_lineno]
    if not sites and not (line and evidence):
        sites = checks
    result = {}
    for stmt, _, args in sites:
        if calls := _flow(method, stmt, args):
            result.update(check=stmt.lineno, calls=sorted(calls), defaults=not any(calls.values()))
            break
    # A check preceding the repeated HEAD failure reached completion. Later
    # checks are obligations to review, not evidence of a passing assertion.
    if line:
        earlier = [stmt.lineno for stmt, _, _ in checks if stmt.end_lineno < line]
        if earlier:
            result["before_failure"] = earlier
    siblings = [stmt.lineno for stmt, _, _ in checks if stmt.lineno != result.get("check")]
    if siblings:
        result["related"] = siblings
    if original["sha256"] != current["sha256"]:
        kept = Counter(_key(name, args) for _, name, args in checks)
        for stmt, name, args in _sites(_read(stage, original)):
            key = _key(name, args)
            if kept[key]:
                kept[key] -= 1
            else:
                result.setdefault("changed_from_first", []).append(stmt.lineno)
    return result or None


def rejected_submit(events):
    """Only SDK validation of a single unexecuted call is retryable."""
    actions = [e for e in events if e.get("kind") == "ActionEvent"]
    errors = [e for e in events if e.get("kind") == "AgentErrorEvent"]
    if len(actions) != 1 or len(errors) != 1:
        return None
    action, error = actions[0], errors[0]
    call = action.get("tool_call") or {}
    raw = call.get("arguments")
    if (action.get("action") is not None or not action.get("tool_call_id")
            or error.get("tool_call_id") != action["tool_call_id"]
            or action.get("tool_name") != "submit_test" or error.get("tool_name") != "submit_test"
            or not isinstance(raw, str) or events.index(action) >= events.index(error)
            or call.get("id", action["tool_call_id"]) != action["tool_call_id"]
            or call.get("name", "submit_test") != "submit_test"
            or any(e.get("kind") == "ObservationEvent" for e in events)):
        return None
    validation = error.get("validation_errors")
    if not validation:
        # An undecodable argument string fails before SDK schema validation.
        # Do not guess at truncated Python, replay the call or expose its text.
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            pass
        else:
            # The SDK may replace malformed JSON with this diagnostic envelope.
            if (not isinstance(payload, dict) or payload.get("_openhands_malformed_tool_call") is not True
                    or not error.get("error") or payload.get("error") != error["error"]):
                return None
        return {"arguments_sha256": sha(raw.encode()), "fields": [], "malformed_json": True}
    fields = sorted({v["loc"][0] for v in validation
                     if v.get("loc") and v["loc"][0] in ("source", "behavior")})
    return {"arguments_sha256": sha(raw.encode()), "fields": fields}
