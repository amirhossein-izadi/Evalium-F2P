"""Verify fallback selection against the screened tests and recorded executions."""

import json
from itertools import chain
from pathlib import Path

from ..case import sha
from ..evaluation import FINAL_REPEATS, panel_passed, verdict
from ..generation.final_selection import incumbent_replay_order, qualified
from ..generation.selection import select_candidate
from ..sandbox import reference_verdict


def verify_selection_replays(stage, attempts, *, enabled, behavioral=False, expected_preference=None, instance=None):
    path = stage / "report.json"
    if not enabled and not path.is_file():
        return
    report = json.loads(path.read_bytes())
    if behavioral != ("behavioral_selection" in report):
        raise ValueError("missing or unexpected behavioral selection ledger")
    if not enabled:
        if "selection_replays" in report:
            raise ValueError("unexpected fallback replay ledger")
        return

    generation = report["generation"]
    prefer_revision = generation["prefer_revision_on_equal_coverage"]
    if type(prefer_revision) is not bool:
        raise ValueError("missing fallback selection policy")
    if expected_preference is not None and prefer_revision != expected_preference:
        raise ValueError("fallback selection policy disagrees with experiment")
    if behavioral:
        from ..generation.behavioral_selection import replay_selection

        if prefer_revision or generation["protocol"] != json.loads((stage / "protocol.json").read_bytes()):
            raise ValueError("behavioral selection policy mismatch")
        attempts, reason = replay_selection(stage, attempts, report["behavioral_selection"], instance)
        selected = attempts[-1]
        # Only promoted incumbents may be restored, newest first.
        prefer_revision = True
    else:
        selected, reason = select_candidate(attempts, prefer_revision_on_tie=prefer_revision)
    score = report["score"]
    if "selection_replays" in report:
        selected, reason = _replay_choice(stage, attempts, selected, reason, report["selection_replays"], score,
                                         prefer_revision, instance)
    elif not qualified(score):
        raise ValueError("missing fallback replay ledger")
    else:
        verified = _verify_observations(score["observations"], score["p2p"], instance)
        if not qualified(verified) or verdict(verified) != score["verdict"]:
            raise ValueError("final observations require a fallback replay")

    if (generation["selected"] != selected["artifact"] or generation["selection_reason"] != reason
            or report["candidate_sha256"] != selected["sha256"]
            or sha((stage / "selected.py").read_bytes()) != selected["sha256"]):
        raise ValueError("final selection disagrees with fallback replay ledger")


def _replay_choice(stage, attempts, initial, reason, ledger, final_score, prefer_revision, instance):
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("empty fallback replay ledger")
    order = chain((initial,), incumbent_replay_order(attempts, initial, prefer_revision_on_tie=prefer_revision))
    selected, selected_trial = initial, ledger[0]
    for index, trial in enumerate(ledger):
        candidate = next(order, None)
        if candidate is None or (trial["artifact"], trial["sha256"]) != (candidate["artifact"], candidate["sha256"]):
            raise ValueError("fallback trial is out of order or disagrees with screening")
        artifact = trial["artifact"]
        if Path(artifact).name != artifact or sha((stage / artifact).read_bytes()) != trial["sha256"]:
            raise ValueError("fallback trial candidate changed")
        if type(trial["behavioral_candidate"]) is not bool or type(trial["p2p"]) is not bool:
            raise ValueError("invalid fallback trial verdict flags")
        if "evidence" not in trial:
            raise ValueError("fallback trial observations were not recorded")
        evidence = trial["evidence"]
        reference = _verify_observations(evidence["observations"], evidence["p2p"], instance)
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


def _verify_observations(observations, panel, instance):
    baseline, joint = panel["baseline"], panel["with_candidate"]
    if ([row["revision"] for row in observations] != ["base", "head"] * FINAL_REPEATS
            or [row["revision"] for row in baseline] != ["base", "head"] or joint["revision"] != "head"):
        raise ValueError("incomplete fallback trial observations")
    if panel["passed"] is not panel_passed(baseline, joint):
        raise ValueError("fallback trial P2P disagrees with observations")
    return {**reference_verdict(observations, instance), "p2p": panel}
