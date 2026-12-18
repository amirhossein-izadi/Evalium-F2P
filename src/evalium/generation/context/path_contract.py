"""Narrow path argument evidence for reproducible setup failures."""
import ast
from pathlib import Path
import re


def path_coercion(calls, observations):
    """Link a writer's str(path) keyword to an attempted path join in the callee."""
    names = set()
    for row in observations:
        lines = (row.get("detail") or "").rstrip().splitlines()
        if (row.get("exception") != "TypeError" or len(lines) < 3
                or lines[-1] != "TypeError: unsupported operand type(s) for /: 'str' and 'str'"):
            return None
        # Python 3.11+ can insert a caret line beneath the expression.
        index = -3 if re.fullmatch(r"[ ~^]+", lines[-2]) else -2
        if len(lines) <= -index or not lines[index - 1].startswith(('  File "/repo/', '  File "/testbed/')):
            return None
        try:
            statement = ast.parse(lines[index].strip())
        except (SyntaxError, ValueError, RecursionError):
            return None
        joins = [n for n in ast.walk(statement) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)]
        if (len(joins) != 1 or not isinstance(joins[0].left, ast.Name)
                or not isinstance(joins[0].right, ast.Constant) or not isinstance(joins[0].right.value, str)):
            return None
        names.add(joins[0].left.id)
    matches = [kw for call in calls for kw in call.keywords
               if names == {kw.arg} and isinstance(kw.value, ast.Call)
               and isinstance(kw.value.func, ast.Name) and kw.value.func.id == "str"
               and len(kw.value.args) == 1 and not kw.value.keywords
               and isinstance(kw.value.args[0], ast.Name)]
    if len(matches) == 1:
        kw = matches[0]
        return {"kind": "path_coercion", "line": kw.value.lineno, "parameter": kw.arg,
                "variable": kw.value.args[0].id}
    return None


_FRAME = re.compile(r'  File "/(?:repo|testbed)/([^"]+\.py)", line ([0-9]{1,7}), in (\w+)')


def base_path_type(index, row, site):
    """Return an unambiguous imported annotation from the base frame only."""
    frames = []
    for obs in row["observations"]:
        if obs["revision"] == "base":
            matches = _FRAME.findall(obs.get("detail", ""))
            if matches:
                frames.append(matches[-1])
    if len(frames) != 2 or frames[0] != frames[1]:
        return None
    filename, line, name = frames[0]
    path = Path(filename)
    tree, _ = index.base_module(path)
    if tree is None:
        return None
    params = [arg.annotation for node in ast.walk(tree)
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
              and node.lineno <= int(line) <= node.end_lineno
              for arg in node.args.args + node.args.kwonlyargs if arg.arg == site["parameter"]]
    if len(params) != 1 or not isinstance(params[0], ast.Name):
        return None
    sources = [f"{node.module}.{alias.name}" for node in tree.body
               if isinstance(node, ast.ImportFrom) and not node.level and node.module
               for alias in node.names if (alias.asname or alias.name) == params[0].id]
    if len(sources) == 1 and len(sources[0]) <= 200:
        return {"parameter": site["parameter"], "base_annotation": sources[0],
                "path": filename, "line": int(line)}
    return None
