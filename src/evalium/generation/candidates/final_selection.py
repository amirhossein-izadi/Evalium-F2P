"""Replay an incumbent when the preferred test no longer qualifies."""

from ...artifacts import sha
from ...scoring.evaluation import final_score
from .selection import select_candidate


def score_screened(sandbox, run, selected):
    candidate = (run / selected["artifact"]).read_bytes()
    if sha(candidate) != selected["sha256"]:
        raise ValueError(f"Screened candidate changed before scoring: {run.name}")
    return candidate, final_score(sandbox, candidate, audit=True)


def qualified(score):
    return score["behavioral_candidate"] and score["p2p"]["passed"]


def relaunch_incumbent(sandbox, run, attempts, selected, score, *, prefer_revision_on_tie):
    """Try screened incumbents only. Each needs its own independent final score."""
    ledger = [_trial(selected, score)]
    for prior in incumbent_replay_order(attempts, selected, prefer_revision_on_tie=prefer_revision_on_tie):
        source, prior_score = score_screened(sandbox, run, prior)
        ledger.append(_trial(prior, prior_score))
        if qualified(prior_score):
            return (prior, source, prior_score), ledger
    return None, ledger


def incumbent_replay_order(attempts, selected, *, prefer_revision_on_tie):
    """Yield earlier distinct candidates in the order the selector would replay them."""
    alternatives = []
    for attempt in attempts:
        if attempt == selected:
            break
        if attempt["behavioral_candidate"] and attempt["sha256"] != selected["sha256"]:
            alternatives.append(attempt)
    while alternatives:
        prior, _ = select_candidate(alternatives, prefer_revision_on_tie=prefer_revision_on_tie)
        yield prior
        alternatives = [attempt for attempt in alternatives if attempt["sha256"] != prior["sha256"]]


def _trial(candidate, score):
    return {
        "artifact": candidate["artifact"],
        "sha256": candidate["sha256"],
        "verdict": score["verdict"],
        "behavioral_candidate": score["behavioral_candidate"],
        "p2p": score["p2p"]["passed"],
        "evidence": {"observations": score["observations"], "p2p": score["p2p"]},
    }
