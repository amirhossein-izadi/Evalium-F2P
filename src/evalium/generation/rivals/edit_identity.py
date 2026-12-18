"""Path-bound identity for equivalent Python training edits and holdouts."""

import ast

from ...artifacts import sha


def tree_id(path, content):
    structure = ast.dump(ast.parse(content))
    return "ast:" + sha(path.encode() + b"\0" + structure.encode())
