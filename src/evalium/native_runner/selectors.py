"""Resolve benchmark aliases to exact repository-local Python test functions."""

import ast
from pathlib import Path, PurePosixPath
import re
import tokenize


_DEFAULT_TEST_PATTERNS = ("test_*.py", "*_test.py", "test.py", "tests.py")
IDENTIFIER = r"[A-Za-z_]\w*"
DOTTED_ID = IDENTIFIER + r"(?:\." + IDENTIFIER + r"){1,}"
UNITTEST_DISPLAY = re.compile(r"(test\w*) \((" + DOTTED_ID + r")\)", re.ASCII)


def unittest_label(display):
    """Accept a canonical unittest ID or recover it from a verbose label."""
    if (display.count(".") >= 2 and re.fullmatch(DOTTED_ID, display, re.ASCII)
            and display.rsplit(".", 1)[-1].startswith("test")):
        return display
    match = UNITTEST_DISPLAY.fullmatch(display)
    if not match:
        return None
    method, owner = match.groups()
    if owner.endswith("." + method):
        return owner if owner.count(".") >= 2 else None
    return owner + "." + method


def unittest_source_selector(root, label, *, search_root="."):
    if not label or label.count(".") < 2 or not re.fullmatch(DOTTED_ID, label, re.ASCII):
        return None
    module, owner, method = label.rsplit(".", 2)
    root = Path(root).resolve()
    base = PurePosixPath(module.replace(".", "/"))
    if not base.is_relative_to(search_root):
        base = PurePosixPath(search_root) / base
    paths = [base.with_suffix(".py"), base / "__init__.py"]
    files = [path for path in paths if (root / path).resolve().is_relative_to(root) and (root / path).is_file()]
    return "::".join((files[0].as_posix(), owner, method)) if len(files) == 1 else None


def resolve_unittest_labels(selectors, root=None, changed_files=(), *, search_root="."):
    """Map exact IDs and short descriptions to runner IDs within the patched test files."""
    labels = {selector: unittest_label(selector) for selector in selectors}
    missing = {selector: [] for selector, label in labels.items() if label is None}
    if missing and root is not None:
        root = Path(root).resolve()
        for name in sorted(set(changed_files or ())):
            path = PurePosixPath(name)
            try:
                relative = path.relative_to(search_root)
            except ValueError:
                continue
            file = (root / path).resolve()
            if (path.suffix != ".py" or path.is_absolute() or ".." in path.parts
                    or not file.is_relative_to(root) or not file.is_file()):
                continue
            module_parts = relative.with_suffix("").parts
            if module_parts[-1] == "__init__":
                module_parts = module_parts[:-1]
            if not module_parts or not all(re.fullmatch(IDENTIFIER, part, re.ASCII) for part in module_parts):
                continue
            try:
                with tokenize.open(file) as stream:
                    body = ast.parse(stream.read(), filename=name).body
            except (OSError, SyntaxError, UnicodeError):
                continue
            for owner in body:
                if not isinstance(owner, ast.ClassDef):
                    continue
                for method in owner.body:
                    if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) or not method.name.startswith("test"):
                        continue
                    doc = ast.get_docstring(method, clean=False)
                    # unittest.TestCase.shortDescription uses the first stripped docstring line.
                    description = doc.strip().partition("\n")[0].strip() if doc else ""
                    label = ".".join((*module_parts, owner.name, method.name))
                    if description in missing and re.fullmatch(DOTTED_ID, label, re.ASCII):
                        missing[description].append(label)
    for selector, hits in missing.items():
        if len(hits) != 1:
            return None
        labels[selector] = hits[0]
    return labels if len(set(labels.values())) == len(selectors) else None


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
