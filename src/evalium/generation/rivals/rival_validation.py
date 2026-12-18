"""Require an executable public witness before using a surviving training edit."""

import ast
import json

from ...artifacts import sha
from ...execution.sandbox import reference_verdict
from ...scoring.outcomes import outcome
from .assertion_repair import _assertion
from .edit_identity import tree_id
from .review_probes import observe_twice, variant_worker
from .rival_inputs import siblings


def proof_digest(record):
    return sha(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())


def _usable(probe, test):
    rows = probe["reference"]
    head = [row for row in rows if row["revision"] == "head"]
    base = [row for row in rows if row["revision"] == "base"]
    joint = probe["joint"]
    return (len(rows) == 4 and len(head) == len(base) == 2 and outcome(head, test) == "accepted"
            and all(o.get("test") == test for o in base)
            and reference_verdict(rows, None)["behavioral_candidate"] and joint is not None
            and joint["revision"] == "head" and joint["status"] == "passed"
            and joint.get("panel", {}).get("status") == "passed")


def _confirmed(probe, source, test):
    if not _usable(probe, test):
        if probe["runs"]:
            raise ValueError("Unqualified public probe")
        return set()
    lines = {node.lineno for node in ast.walk(ast.parse(source)) if _assertion(node)}
    result = set()
    for key, runs in probe["runs"].items():
        if len(runs) != 2 or any(o["revision"] != "head" for o in runs):
            raise ValueError("Incomplete rival validation")
        if outcome(runs, test) == "rejected" and runs[0].get("test_line") in lines:
            result.add(key)
    return result


def _restrict(row, keep):
    return {**row, **{name: {k: v for k, v in row[name].items() if k in keep}
                      for name in ("observations", "outcomes")}}


def qualify(training, first, anchor):
    """Do not show unsupported survivors or award promotion for killing them."""
    source = (training.directory / anchor["artifact"]).read_bytes()
    if sha(source) != first["sha256"]:
        raise ValueError("Rival draft changed")
    test = anchor["observations"][0].get("test")
    box = training.sandbox
    probes, hints = [], {}
    pending = {k for k, v in first["outcomes"].items() if v == "accepted"}
    for sibling, change in siblings(source) if pending else ():
        reference = box.verify(sibling, repeats=2)
        probe = {"sha256": sha(sibling), "change": change, "reference": reference["observations"],
                 "joint": None, "runs": {}}
        probes.append(probe)
        if not reference["behavioral_candidate"]:
            continue
        probe["joint"] = box.observe("head", sibling, "combined")
        if not _usable(probe, test):
            continue
        for key in sorted(pending):
            with variant_worker(box, training.rivals[key]) as worker:
                probe["runs"][key] = observe_twice(worker, sibling, test)["runs"]
        for key in _confirmed(probe, sibling, test):
            hints[key] = change
            pending.remove(key)
        if not pending:
            break

    keep = set(hints) | {k for k, v in first["outcomes"].items() if v == "rejected"}
    training.qualification = {
        "screened": [{**r.describe(), "tree_id": tree_id(r.path, r.content)} for r in training.rivals.values()],
        "initial": first, "controls": training.controls, "probes": probes, "confirmed": hints,
    }
    training.rivals = {k: v for k, v in training.rivals.items() if k in keep}
    training.controls = {k: v for k, v in training.controls.items() if k in keep}
    return _restrict(first, keep)


def verify_qualification(stage, ledger, anchor):
    """Replay the filter from the exact draft, controls, probes and raw observations."""
    from .hardening import verify_measurement

    record = ledger["qualification"]
    initial, controls = record["initial"], record["controls"]
    keys = {e["id"] for e in record["screened"]}
    if (len(keys) != len(record["screened"]) or set(controls) != (keys if initial["reference_eligible"] else set())
            or any(c["revision"] != "head" for c in controls.values())):
        raise ValueError("Invalid original rival inventory")
    verify_measurement(initial, anchor, controls)
    source = (stage / anchor["artifact"]).read_bytes()
    if sha(source) != initial["sha256"]:
        raise ValueError("Unbound validation source")
    pending = {k for k, v in initial["outcomes"].items() if v == "accepted"}
    hints = {}
    test = anchor["observations"][0].get("test")
    rows = iter(record["probes"])
    for sibling, change in siblings(source) if pending else ():
        probe = next(rows, None)
        if (not probe or probe["sha256"] != sha(sibling) or probe["change"] != change
                or [o["revision"] for o in probe["reference"]] != ["base", "head"] * 2
                or (probe["joint"] is not None) != reference_verdict(probe["reference"], None)["behavioral_candidate"]
                or set(probe["runs"]) != (pending if _usable(probe, test) else set())):
            raise ValueError("Unbound public probe")
        for key in _confirmed(probe, sibling, test):
            hints[key] = change
            pending.remove(key)
        if not pending:
            break
    keep = set(hints) | {k for k, v in initial["outcomes"].items() if v == "rejected"}
    if (list(rows) or hints != record["confirmed"]
            or [e for e in record["screened"] if e["id"] in keep] != ledger["offered_edits"]
            or {k: v for k, v in controls.items() if k in keep} != ledger["controls"]
            or _restrict(initial, keep) != ledger["attempts"][0]):
        raise ValueError("Unsupported training evidence")
