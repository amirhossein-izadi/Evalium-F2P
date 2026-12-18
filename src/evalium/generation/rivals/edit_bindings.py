"""Check whether a patch undo removes a binding used by retained code."""

import ast
import builtins
import symtable
from collections import Counter

from ..context.access_context import MAX_FILES, body_nodes, definitions, read_module


def _bindings(function):
    assigned, read = {}, {}
    args = function.args
    excluded = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                args.vararg, args.kwarg) if a}
    for node in body_nodes(function):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            excluded.update(node.names)
        elif isinstance(node, (ast.ImportFrom, ast.Import)):
            excluded.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            excluded.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assigned[node.id] = min(assigned.get(node.id, node.lineno), node.lineno)
            elif isinstance(node.ctx, ast.Load):
                read[node.id] = min(read.get(node.id, node.lineno), node.lineno)
    return {key: line for key, line in assigned.items() if key not in excluded}, read, excluded


def _functions(tree):
    entries = [((owner, fn.name), fn) for owner, fn in definitions(tree.body)]
    counts = Counter(name for name, _ in entries)
    return {name: fn for name, fn in entries if counts[name] == 1}


def stranded_reads(original, proposed):
    """Flag a newly earlier load or removed sole binding. This is a proposal heuristic."""
    functions = _functions(original)
    for name, fn in _functions(proposed).items():
        if name not in functions:
            continue
        previous, old_reads, _ = _bindings(functions[name])
        assigned, reads, excluded = _bindings(fn)
        for key in sorted((previous.keys() & reads.keys()) - excluded):
            if key not in old_reads or previous[key] >= old_reads[key]:
                continue
            if key not in assigned or reads[key] < assigned[key]:
                yield {"function": fn.name, "name": key, "line": reads[key],
                       "reason": "binding_removed" if key not in assigned else "load_before_binding"}


def _globals(tree):
    # Python resolves names differently in comprehensions, methods and class
    # bodies. Use the compiler's symbol table instead of matching bare strings.
    root = symtable.symtable(ast.unparse(tree), "<edit>", "exec")
    bound = {s.get_name() for s in root.get_symbols() if s.is_imported() or s.is_assigned()}
    references = set()
    stack = [root]
    while stack:
        scope = stack.pop()
        stack.extend(scope.get_children())
        references.update(s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced())
    return bound, references


class EditChecks:
    """Screen risky proposals using only production HEAD and the public diff.

    Cross-file calls are hints, not proof of runtime receiver type. Restrict
    them to changed call sites and a unique definition in the changed files.
    """
    def __init__(self, sandbox):
        self.trees = {}
        self.methods = Counter()
        self.calls = {}
        for path, lines in sorted(sandbox.changed.items()):
            if len(self.trees) >= MAX_FILES:
                break
            if not path.endswith(".py"):
                continue
            tree = read_module(sandbox.case.head.resolve(), path)
            if tree is None:
                continue
            self.trees[path] = tree
            self.methods.update(fn.name for owner, fn in definitions(tree.body) if owner)
            changed = set(lines)
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.lineno in changed):
                    self.calls.setdefault(node.func.attr, []).append((path, node.func.lineno))

    def risks(self, path, proposed):
        original = self.trees.get(path)
        if original is None:
            return
        yield from stranded_reads(original, proposed)
        before, _ = _globals(original)
        after, used = _globals(proposed)
        for name in sorted(((before - after) & used) - vars(builtins).keys()):
            yield {"name": name, "reason": "module_binding_removed"}
        retained = {fn.name for owner, fn in definitions(proposed.body) if owner}
        for owner, fn in definitions(original.body):
            if not owner or fn.name in retained or self.methods[fn.name] != 1:
                continue
            for other, line in self.calls.get(fn.name, ()):
                if other != path:
                    yield {"name": fn.name, "reason": "removed_method_with_changed_caller",
                           "caller_path": other, "line": line}
                    break
