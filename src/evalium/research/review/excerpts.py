"""Extract a single reviewable method from a frozen source or selector."""
import ast

from ...developer_selectors import django_source_selector
from ...native_runner.selectors import function_selector, resolve_function_selectors


def test_excerpt(root, selector, changed_files=None):
    """Extract the selected developer function or method, including decorators."""
    if "::" not in selector:
        if function_selector(selector):
            try:
                selector = resolve_function_selectors(root, [selector], changed_files)[selector]
            except (ValueError, SyntaxError, OSError):
                return None
        else:
            selector = django_source_selector(root, selector)
        if selector is None:
            return None
    file, *names = selector.split("[", 1)[0].split("::")
    path = (root / file).resolve()
    if not names or not path.is_relative_to(root.resolve()) or not path.is_file():
        return None
    try:
        return method_excerpt(path.read_text(), names)
    except UnicodeError:
        return None


def method_excerpt(source, names):
    if not names:
        return None
    lines = source.splitlines()
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return None
    for name in names:
        matches = [node for node in body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == name]
        if len(matches) != 1:
            return None
        node, = matches
        body = node.body
    if isinstance(node, ast.ClassDef):
        return None
    first = min([node.lineno] + [item.lineno for item in node.decorator_list])
    return "\n".join(lines[first - 1:node.end_lineno])
