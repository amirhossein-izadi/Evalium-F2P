"""Identify narrowly attributable public keyword changes without granting F2P credit."""

import ast
import re
from pathlib import Path

from .access_context import definitions, read_module
from .access_routes import module_name
from ..tools.symbols import production_path


UNEXPECTED_KEYWORD = re.compile(
    r"^TypeError: ([\w.]+)\(\) got an unexpected keyword argument ['\"]([A-Za-z_]\w*)['\"]$",
    re.MULTILINE,
)


def _dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _dotted_name(node.value)
        if owner:
            return f"{owner}.{node.attr}"
    return None


def _imported_names(tree):
    bindings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for imported in node.names:
                bindings.setdefault(imported.asname or imported.name, set()).add(f"{node.module}.{imported.name}")
        elif isinstance(node, ast.Import):
            for imported in node.names:
                target = imported.name if imported.asname else imported.name.partition(".")[0]
                bindings.setdefault(imported.asname or target, set()).add(target)
    return bindings


def _public_call(candidate, failure_line, target, keyword):
    try:
        tree = ast.parse(candidate)
    except (SyntaxError, ValueError, UnicodeError):
        return None
    bindings = _imported_names(tree)
    reassigned = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    reassigned.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    names = []
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Call) or not node.lineno <= failure_line <= node.end_lineno
                or not any(arg.arg == keyword for arg in node.keywords)):
            continue
        parts = (_dotted_name(node.func) or "").split(".")
        possibilities = bindings.get(parts[0], ())
        if len(possibilities) != 1 or parts[0] in reassigned:
            continue
        name = ".".join([next(iter(possibilities)), *parts[1:]])
        public = all(part.isidentifier() and not part.startswith("_") for part in name.split("."))
        if public and (target is None or name.rsplit(".", 1)[-1] == target):
            names.append(name)
    return names[0] if len(names) == 1 else None


def _keyword_support(root, path, owner, name, keyword):
    tree = read_module(root, path)
    if tree is None:
        return None
    matches = [node for declared_owner, node in definitions(tree.body)
               if declared_owner == owner and node.name == name]
    if len(matches) != 1:
        return None
    node = matches[0]
    args = node.args
    accepts = bool(args.kwarg) or any(arg.arg == keyword for arg in (*args.args, *args.kwonlyargs))
    return accepts, node.lineno, node.body[0].lineno


def public_keyword_change(case, changed, candidate, verdict):
    """Return corroborating evidence for review, or abstain if attribution is ambiguous."""
    if verdict.get("failure_kind") != "unattributed_exception":
        return None
    failure = next(ob for ob in verdict["observations"] if ob["revision"] == "base")
    match = UNEXPECTED_KEYWORD.search(failure.get("detail") or "")
    if failure.get("exception") != "TypeError" or not failure.get("test_line") or not match:
        return None
    name, keyword = match.groups()
    owner, attr = name.rsplit(".", 1) if "." in name else (None, name)
    if owner is not None and (attr != "__init__" or "." in owner):
        return None
    # Older interpreters print just "__init__" at Python call boundaries.
    # Require an unambiguous imported call on the actual failure line in that case.
    target = owner or (None if attr == "__init__" else attr)
    symbol = _public_call(candidate, failure["test_line"], target, keyword)
    issue = getattr(case.instance, "issue_full", "") or case.instance.issue
    if symbol is None or not re.search(rf"\b{re.escape(keyword)}\b", issue):
        return None
    imported_module, terminal = symbol.rsplit(".", 1)
    if attr == "__init__":
        owner = terminal
    base_root, head_root = case.base.resolve(), case.head.resolve()
    locations = []
    for path, lines in changed.items():
        path = Path(path)
        if not production_path(path):
            continue
        module = module_name(path)
        if module != imported_module and not module.startswith(imported_module + "."):
            continue
        base = _keyword_support(base_root, path, owner, attr, keyword)
        head = _keyword_support(head_root, path, owner, attr, keyword)
        if base and head and not base[0] and head[0] and any(head[1] <= line <= head[2] for line in lines):
            locations.append({"path": path.as_posix(), "base_line": base[1], "head_line": head[1]})
    if len(locations) != 1:
        return None
    return {
        "kind": "issue_named_keyword_added_in_pr", "symbol": symbol, "keyword": keyword, **locations[0],
        "test_line": failure["test_line"],
        "qualification": "requires_behavioral_assertion_and_independent_review",
    }
