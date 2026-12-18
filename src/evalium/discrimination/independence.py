"""Exclude panel variants that overlap with generator feedback edits."""
from ..artifacts import sha
from ..generation.rivals.edit_identity import tree_id


def shared_feedback_edit(snapshot, edits):
    for path, digest in edits:
        file = (snapshot / path).resolve()
        if not file.is_relative_to(snapshot.resolve()):
            raise ValueError("Invalid feedback edit path")
        if not file.is_file():
            continue
        content = file.read_bytes()
        if digest.startswith("ast:"):
            try:
                if tree_id(path, content) == digest:
                    return True
            except (SyntaxError, ValueError, RecursionError):
                # An unreadable variant cannot demonstrate independence.
                return True
        elif sha(path.encode() + b"\0" + content) == digest:
            return True
    return False


def feedback_edit_keys(report, sandbox=None):
    """Recover AST identities from the pinned snapshots for older byte-only ledgers."""
    rivals = None
    edits = set()
    for evidence in ("review_conversion", "hardening", "behavioral_selection"):
        record = report.get(evidence, {})
        # Count even the discarded training edits when excluding held-out overlap.
        for edit in [*record.get("offered_edits", []), *record.get("qualification", {}).get("screened", [])]:
            edits.add((edit["path"], edit["id"]))
            if "tree_id" in edit:
                edits.add((edit["path"], edit["tree_id"]))
            elif sandbox is not None:
                from ..generation.rivals.review_probes import public_rivals

                if rivals is None:
                    rivals = public_rivals(sandbox)
                rival = rivals.get(edit["id"])
                if rival is None or rival.path != edit["path"]:
                    raise ValueError("Cannot verify the identity of a generation feedback edit")
                edits.add((rival.path, tree_id(rival.path, rival.content)))
    return edits
