"""Public-patch partial fixes used only for feedback, never as held-out scores."""

import ast
import json
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory

from ...artifacts import sha
from ...scoring.outcomes import outcome
from ...execution.sandbox import Sandbox


@dataclass(frozen=True)
class Rival:
    path: str
    line: int
    change: str
    content: bytes

    def describe(self):
        return {
            "id": sha(self.path.encode() + b"\0" + self.content),
            "path": self.path,
            "line": self.line,
            "change": self.change,
        }


def edits(path, before, after, changed):
    """Omit one newly changed mapping entry, or revert one independent edit block."""
    lines = after.splitlines(keepends=True)
    old = before.splitlines(keepends=True)
    blocks = [
        b for b in SequenceMatcher(None, old, lines).get_opcodes() if b[0] != "equal"
    ]
    for node in ast.walk(ast.parse(after)):
        if not isinstance(node, ast.Dict) or len(node.keys) < 2:
            continue
        for key, value in zip(node.keys, node.values):
            if (
                key is None
                or key.lineno not in changed
                or key.lineno != value.end_lineno
            ):
                continue
            i = key.lineno - 1
            # Delete only a whole entry occupying its own line.
            if lines[i][: key.col_offset].strip() or lines[i][
                value.end_col_offset :
            ].strip() not in (b",", b""):
                continue
            yield Rival(
                path,
                i + 1,
                "omit mapping entry " + ast.unparse(key)[:100],
                b"".join(lines[:i] + lines[i + 1 :]),
            )
    for _, i, j, a, b in blocks:
        if a == b or b - a > 60 or j - i > 60:
            continue
        yield Rival(
            path,
            a + 1,
            "restore this change block to its base version",
            b"".join(lines[:a] + old[i:j] + lines[b:]),
        )


def public_rivals(sandbox, limit=8, *, filter_equivalent=False):
    result = {}
    for path, changed in sorted(sandbox.changed.items()):
        base, head = (root / path for root in (sandbox.case.base, sandbox.case.head))
        if not all(
            p.resolve().is_relative_to(root.resolve())
            and p.is_file()
            and p.stat().st_size <= 128_000
            for p, root in ((base, sandbox.case.base), (head, sandbox.case.head))
        ):
            continue
        before, after = base.read_bytes(), head.read_bytes()
        if not before.isascii() or not after.isascii():
            # AST columns are UTF-8 bytes; support UTF-8 source but skip legacy encodings.
            try:
                before.decode("utf-8")
                after.decode("utf-8")
            except UnicodeDecodeError:
                continue
        try:
            if filter_equivalent:
                head_ast = ast.dump(ast.parse(after))
                base_ast = ast.dump(ast.parse(before))
            for rival in edits(path, before, after, set(changed)):
                if rival.content in (before, after):
                    continue
                try:
                    compile(rival.content, path, "exec", dont_inherit=True)
                    # Filter before the proposal budget. A blank line or a comment
                    # must not displace a real edit in a held-out panel.
                    if filter_equivalent and ast.dump(ast.parse(rival.content)) in (base_ast, head_ast):
                        continue
                except (SyntaxError, ValueError):
                    continue
                result[rival.describe()["id"]] = rival
                if len(result) == limit:
                    return result
        except (SyntaxError, ValueError, RecursionError):
            continue
    return result


@contextmanager
def variant_worker(sandbox, rival):
    with TemporaryDirectory(prefix="evalium-review-probe-") as tmp:
        root = Path(tmp) / "head"
        shutil.copytree(
            sandbox.case.head,
            root,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        target = root / rival.path
        if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
            raise ValueError("Review edit must target a file inside its snapshot")
        target.write_bytes(rival.content)
        worker = Sandbox(
            replace(sandbox.case, head=root),
            sandbox.image,
            platform=sandbox.platform,
            python=sandbox.python,
            native_panel=sandbox.native_panel,
        )
        worker.changed = {}
        yield worker


def observe_twice(worker, source, test):
    runs = [worker.observe("head", source) for _ in range(2)]
    return {"outcome": outcome(runs, test), "runs": runs}


def check_gap(sandbox, rival, draft, draft_test, probe):
    reference = sandbox.verify(probe, repeats=2)
    evidence = {
        "rival": rival.describe(),
        "probe_sha256": sha(probe),
        "draft_sha256": sha(draft),
        "reference": reference,
    }
    if not reference["behavioral_candidate"]:
        return {**evidence, "status": "invalid_reference"}
    test = reference["observations"][0].get("test")
    with variant_worker(sandbox, rival) as worker:
        panel = worker.observe("head", b"", "panel")
        evidence["preexisting"] = panel
        if panel["status"] != "passed":
            return {**evidence, "status": "invalid_variant"}
        evidence["draft"] = observe_twice(worker, draft, draft_test)
        if evidence["draft"]["outcome"] != "accepted":
            return {**evidence, "status": "gap_not_demonstrated"}
        evidence["probe"] = observe_twice(worker, probe, test)
    return {
        **evidence,
        "status": "confirmed"
        if evidence["probe"]["outcome"] == "rejected"
        else "probe_not_discriminating",
    }


def review_with_probe(llm, sandbox, draft, source):
    from ..revision.behavior_judge import review_draft

    if not draft["behavioral_candidate"]:
        return {"status": "draft_ineligible", "dispatches": 0}
    rivals = public_rivals(sandbox)
    if not rivals:
        return {"status": "no_applicable_edit", "dispatches": 0}
    review = review_draft(
        llm,
        sandbox.case.instance.issue,
        sandbox.case.patch,
        source.decode(),
        rivals=[r.describe() for r in rivals.values()],
    )
    review["offered_edits"] = [r.describe() for r in rivals.values()]
    if review["status"] != "gap":
        return review
    rival = rivals.get(review["rival_id"])
    if rival is None:
        return {**review, "status": "unknown_rival"}
    evidence = check_gap(
        sandbox,
        rival,
        source,
        draft["observations"][0].get("test"),
        review["probe"].encode(),
    )
    return {
        **review,
        "execution": evidence,
        "status": "gap" if evidence["status"] == "confirmed" else evidence["status"],
    }


def conversion(sandbox, run, attempts, selected):
    """Audit every returned candidate against the training rival after selection is fixed."""
    review = json.loads((run / "behavior-review.json").read_bytes())
    offered = {"offered_edits": review.get("offered_edits", [])}
    if (
        review["status"] != "gap"
        or review.get("execution", {}).get("status") != "confirmed"
    ):
        return {**offered, "status": "no_confirmed_gap", "review": review["status"]}
    rival = public_rivals(sandbox)[review["rival_id"]]
    measured = {}
    with variant_worker(sandbox, rival) as worker:
        for attempt in attempts:
            digest = attempt["sha256"]
            if digest in measured:
                continue
            if digest == review["execution"]["draft_sha256"]:
                measured[digest] = review["execution"]["draft"]
            elif not attempt["behavioral_candidate"]:
                measured[digest] = {"outcome": "ineligible"}
            else:
                source = (run / attempt["artifact"]).read_bytes()
                if sha(source) != digest:
                    raise ValueError("Screened candidate digest mismatch")
                measured[digest] = observe_twice(
                    worker, source, attempt["observations"][0].get("test")
                )
    return {
        **offered,
        "status": "measured",
        "rival_id": review["rival_id"],
        "attempts": measured,
        "selected_sha256": selected["sha256"],
        "selected_outcome": measured[selected["sha256"]]["outcome"],
    }
