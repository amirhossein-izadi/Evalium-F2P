"""Resolve benchmark aliases to exact repository-local Python test functions."""

import ast
from pathlib import Path, PurePosixPath
import re
import tokenize


_DEFAULT_TEST_PATTERNS = ("test_*.py", "*_test.py", "test.py", "tests.py")


def _patterns(test_glob):
    return (test_glob,) if test_glob is not None else _DEFAULT_TEST_PATTERNS


def _test_file(value, search_root, test_glob):
    path = PurePosixPath(value)
    if (path.is_absolute() or ".." in path.parts or path.as_posix() != value
            or not any(path.match(pattern) for pattern in _patterns(test_glob))):
        return False
    try:
        path.relative_to(search_root)
    except ValueError:
        return False
    return True


def function_selector(selector, *, search_root=".", test_glob=None):
    """Recognize a bare function or a file-qualified selector, with either delimiter."""
    match = re.fullmatch(r"(?:(.+\.py)(?:::|:))?(test_\w+)", selector, re.ASCII)
    if match is None:
        return None
    path, function = match.groups()
    if path is not None and not _test_file(path, search_root, test_glob):
        return None
    return path, function


def resolve_function_selectors(root, selectors, changed_files=None, *, search_root=".", test_glob=None):
    """Use the frozen test patch to disambiguate bare selectors when available."""
    root = Path(root).resolve()
    requests = {key: function_selector(key, search_root=search_root, test_glob=test_glob) for key in selectors}
    if not requests or len(requests) != len(selectors) or not all(requests.values()):
        raise ValueError("Unsupported native function selector")

    matches = {key: [] for key in requests}
    paths = {root / path for path, _ in requests.values() if path is not None}
    bare_paths = set()
    if any(path is None for path, _ in requests.values()):
        if changed_files is None:
            for pattern in _patterns(test_glob):
                bare_paths.update((root / search_root).rglob(pattern))
        else:
            bare_paths.update(root / path for path in changed_files if _test_file(path, search_root, test_glob))
        paths.update(bare_paths)

    for path in sorted(paths):
        try:
            path.resolve().relative_to(root)
        except ValueError:
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        wanted = {key: name for key, (explicit, name) in requests.items()
                  if explicit == relative or (explicit is None and path in bare_paths)}
        with tokenize.open(path) as stream:
            source = stream.read()
        if not any(name in source for name in wanted.values()):
            continue
        names = [node.name for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
        for key, name in wanted.items():
            matches[key].extend([relative + "::" + name] * names.count(name))
    if any(len(hits) != 1 for hits in matches.values()):
        raise ValueError("Missing or ambiguous native function selector")
    resolved = {key: hits[0] for key, hits in matches.items()}
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("Multiple selectors identify the same native test function")
    return resolved
