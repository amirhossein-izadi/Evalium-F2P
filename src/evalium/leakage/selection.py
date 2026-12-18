"""Bind selected tests to the screening history, selection policy and frozen study."""

import json
import re
from itertools import chain
from pathlib import Path

from ..artifacts import sha
from ..scoring.evaluation import checked_reference, verdict
from ..generation.candidates.final_selection import incumbent_replay_order, qualified
from ..generation.candidates.selection import select_candidate


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked selection evidence: {path.name}")
    return path.read_bytes()


def _candidate_digest(stage, artifact):
    if not isinstance(artifact, str) or not re.fullmatch(r"(candidate|repair)-[1-9][0-9]*\.py", artifact):
        raise ValueError("invalid screened candidate path")
    return sha(_read(stage / artifact))


def verify_frozen_selections(root, entries):
    """Require a bijection between evaluated forks and verified read_frozen entries."""
    manifest = json.loads(_read(root / "experiment.json"))
    frozen = {}
    for entry in entries:
        arm = entry.get("arm", "guided" if entry["guided"] else "baseline")
        key = entry["model"], entry["instance"], arm
        if key in frozen:
            raise ValueError("duplicate frozen selection")
        frozen[key] = entry
    for model in manifest["models"]:
        for instance in manifest["instances"]:
            case = root / "models" / model["label"] / instance
            result = json.loads(_read(case / "result.json"))
            if result["instance"] != instance:
                raise ValueError("selection instance mismatch")
            for row in result["runs"]:
                if row["status"] != "evaluated":
                    continue
                arm = row["arm"]
                entry = frozen.pop((model["model"], instance, arm), None)
                if entry is None or not arm or Path(arm).name != arm or arm == "..":
                    raise ValueError("evaluated arm missing from frozen study")
                stage = case / arm
                raw = _read(stage / "report.json")
                expected = entry["candidate_sha256"]
                if "candidate_sha256" not in row:
                    raise ValueError(f"{instance}/{arm}: missing result candidate digest")
                if (stage.is_symlink() or sha(raw) != entry["report_sha256"]
                        or row.get("candidate_sha256") != expected
                        or sha(_read(stage / "selected.py")) != expected
                        or _candidate_digest(stage, json.loads(raw)["generation"]["selected"]) != expected):
                    raise ValueError(f"{instance}/{arm}: live selection disagrees with frozen study")
    if frozen:
        raise ValueError("frozen selection lacks an evaluated arm")


def verify_selection_replays(stage, attempts, *, enabled, behavioral=False, expected_preference=None,
                             instance=None, hardening=False):
    report = json.loads(_read(stage / "report.json"))
    if behavioral != ("behavioral_selection" in report):
        raise ValueError("missing or unexpected behavioral selection ledger")
    if not enabled and "selection_replays" in report:
        raise ValueError("unexpected fallback replay ledger")
    if not attempts or stage.is_symlink() or sha(_read(stage / "selected.py")) != report["candidate_sha256"]:
        raise ValueError("selected candidate disagrees with report")
    screened = {}
    for row in attempts:
        artifact = row["artifact"]
        if _candidate_digest(stage, artifact) != row["sha256"] or artifact in screened:
            raise ValueError("changed or duplicate screened candidate")
        screened[artifact] = row

    generation = report["generation"]
    prefer_revision = generation["prefer_revision_on_equal_coverage"]
    if type(prefer_revision) is not bool:
        raise ValueError("missing selection policy")
    if expected_preference is not None and prefer_revision != expected_preference:
        raise ValueError("selection policy disagrees with experiment")
    if hardening:
        # Hardening uses the independently checked promotion ledger, not coverage ranking.
        ledger = report["hardening"]
        if enabled or ledger["selected"] not in screened or ledger["selected_sha256"] != report["candidate_sha256"]:
            raise ValueError("hardening selection disagrees with report")
        selected, reason = screened[ledger["selected"]], "hardening_incumbent"
    elif behavioral:
        from ..generation.candidates.behavioral_selection import replay_selection

        if prefer_revision or generation["protocol"] != json.loads((stage / "protocol.json").read_bytes()):
            raise ValueError("behavioral selection policy mismatch")
        attempts, reason = replay_selection(stage, attempts, report["behavioral_selection"], instance)
        selected = attempts[-1]
        # Only promoted incumbents may be restored, newest first.
        prefer_revision = True
    else:
        selected, reason = select_candidate(attempts, prefer_revision_on_tie=prefer_revision)
    if "selection_replays" in report:
        selected, reason = _replay_choice(attempts, selected, reason, report["selection_replays"], report["score"],
                                          prefer_revision, instance)
    elif enabled:
        score = report["score"]
        if not qualified(score):
            raise ValueError("missing fallback replay ledger")
        verified = checked_reference(score["observations"], score["p2p"], instance)
        if not qualified(verified) or verdict(verified) != score["verdict"]:
            raise ValueError("final observations require a fallback replay")

    if (generation["selected"] != selected["artifact"] or generation["selection_reason"] != reason
            or report["candidate_sha256"] != selected["sha256"]):
        raise ValueError("final selection disagrees with screening or replay policy")


def _replay_choice(attempts, initial, reason, ledger, final_score, prefer_revision, instance):
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("empty fallback replay ledger")
    order = chain((initial,), incumbent_replay_order(attempts, initial, prefer_revision_on_tie=prefer_revision))
    selected, selected_trial = initial, ledger[0]
    for index, trial in enumerate(ledger):
        candidate = next(order, None)
        if candidate is None or (trial["artifact"], trial["sha256"]) != (candidate["artifact"], candidate["sha256"]):
            raise ValueError("fallback trial is out of order or disagrees with screening")
        if type(trial["behavioral_candidate"]) is not bool or type(trial["p2p"]) is not bool:
            raise ValueError("invalid fallback trial verdict flags")
        if "evidence" not in trial:
            raise ValueError("fallback trial observations were not recorded")
        evidence = trial["evidence"]
        reference = checked_reference(evidence["observations"], evidence["p2p"], instance)
        if (reference["behavioral_candidate"] != trial["behavioral_candidate"]
                or reference["p2p"]["passed"] != trial["p2p"] or verdict(reference) != trial["verdict"]):
            raise ValueError("fallback trial verdict disagrees with observations")
        if trial["behavioral_candidate"] and trial["p2p"]:
            if index == 0 or index != len(ledger) - 1:
                raise ValueError("fallback did not stop at the first qualified candidate")
            selected, selected_trial = candidate, trial
            reason = "qualified_incumbent_after_final_replay"
            break
    else:
        if next(order, None) is not None:
            raise ValueError("fallback replay ledger is missing eligible trials")

    if (selected_trial["verdict"] != final_score["verdict"]
            or selected_trial["behavioral_candidate"] != final_score["behavioral_candidate"]
            or selected_trial["p2p"] != final_score["p2p"]["passed"]):
        raise ValueError("final score disagrees with fallback replay ledger")
    if selected_trial["evidence"] != {
        "observations": final_score["observations"], "p2p": final_score["p2p"],
    }:
        raise ValueError("final observations disagree with fallback replay ledger")
    return selected, reason
