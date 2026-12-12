"""Profile saved OpenHands stages without a provider, Docker or developer tests.

Run with Python 3.12 and one or more models/<name> cohort directories.
Only count events from the stage's own turns, excluding inherited fork history.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LOOKUPS = {"read_source", "read_issue", "find_base_examples", "find_entry_points", "route_evidence"}


def read(path):
    return json.loads(path.read_bytes())


def events_for(stage, turn):
    cid = turn["conversation_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", cid):
        raise ValueError("Invalid conversation id")
    roots = {stage, stage.parent / "draft"}
    directories = [p for root in roots if (p := root / "trajectory" / cid / "events").is_dir()]
    if len(directories) != 1:
        raise ValueError("Missing or ambiguous conversation")
    start = turn["start_event_index"]
    stop = start + turn["event_count"]
    paths = sorted(directories[0].glob("event-*.json"))
    selected = [p for p in paths if start <= int(p.name.split("-")[1]) < stop]
    if [int(p.name.split("-")[1]) for p in selected] != list(range(start, stop)):
        raise ValueError("Missing or duplicated SDK events")
    events = [read(p) for p in selected]
    if Counter(e["tool_name"] for e in events if e["kind"] == "ActionEvent") != turn["tool_actions"]:
        raise ValueError("Action counts disagree with SDK usage")
    return events


def stage_events(stage, model):
    usage = read(stage / "usage.json")
    if "skip_reason" in usage and stage.name in {"baseline", "guided"}:
        from evalium.leakage.saturation import verify_skipped_stage

        verify_skipped_stage(stage, read(stage / "protocol.json"), usage)
        if usage["model"] != model:
            raise ValueError("Different model")
        return usage, []
    if usage["model"] != model or not usage["sdk_turns"]:
        raise ValueError("Missing turns or different model")
    events = [event for t in usage["sdk_turns"] for event in events_for(stage, t)]
    return usage, events


def lookup_results(events):
    """Link successful tool observations to their invocation, never to a sibling fork."""
    actions = {e["id"]: e for e in events if e["kind"] == "ActionEvent" and e["tool_name"] in LOOKUPS}
    for event in events:
        if event["kind"] != "ObservationEvent":
            continue
        action = actions.get(event.get("action_id"))
        obs = event["observation"]
        if not action or obs.get("is_error") or not obs.get("payload"):
            continue
        if (event["tool_name"], event["tool_call_id"]) != (action["tool_name"], action["tool_call_id"]):
            raise ValueError("Mismatched action and observation")
        yield action["tool_name"], json.dumps(action["action"], sort_keys=True), obs["payload"]


def profile(usage, events, draft_results):
    ids = [c.get("response_id") for c in usage["calls"]]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Missing or ambiguous response ids")
    actions = defaultdict(set)
    metrics = Counter(stages=1, dispatches=usage["dispatch_count"], recorded_responses=len(ids))
    if "skip_reason" in usage:
        metrics["skipped_refinements"] += 1
    for event in events:
        if event["kind"] == "ActionEvent":
            actions[event["llm_response_id"]].add(event["tool_name"])
        elif event["kind"] == "ConversationErrorEvent":
            metrics["conversation_errors"] += 1
            metrics["iteration_limits"] += int(event["code"] == "MaxIterationsReached")
        elif event["kind"] == "AgentErrorEvent":
            metrics["tool_errors"] += 1
    if actions.keys() - set(ids) or len(ids) > usage["dispatch_count"]:
        raise ValueError("Unmatched response ledger")
    for response in ids:
        tools = actions[response]
        if not tools:
            category = "no_action"
        elif tools <= LOOKUPS:
            category = "lookup_only"
        elif "submit_test" in tools:
            category = "with_submission"
        else:
            category = "other_actions"
        metrics[category] += 1
    for result in lookup_results(events):
        metrics["lookup_observations"] += 1
        if result in draft_results:
            metrics["identical_draft_lookups"] += 1
    return metrics


def check_lookups(events, mode):
    """Revalidate original wire arguments without executing a tool or logging its input."""
    from pydantic import ValidationError

    from evalium.generation.access_context import GROUNDED_WRITER_MODES
    from evalium.generation.tools.base_examples import (
        FindBaseExamples,
        FindGroundedExamples,
    )
    from evalium.generation.tools.source import InspectSource, ReadSource

    grounded = mode in GROUNDED_WRITER_MODES
    schemas = {
        "read_source": InspectSource if grounded else ReadSource,
        "find_base_examples": FindGroundedExamples if grounded else FindBaseExamples,
    }
    counts = Counter()
    for event in events:
        tool = event.get("tool_name")
        if event["kind"] != "ActionEvent" or tool not in schemas:
            continue
        previously_valid = isinstance(event.get("action"), dict)
        try:
            schemas[tool].model_validate_json(event["tool_call"]["arguments"])
        except ValidationError:
            status = "regressed" if previously_valid else "still_invalid"
        else:
            status = "preserved" if previously_valid else "now_valid"
        counts[f"{tool}.{status}"] += 1
    return counts


def census(root, *, validate=False):
    plan = read(root / "cohort.json")
    instances, arms = plan["instances"], plan["arms"]
    if not instances or not arms or any(len(set(xs)) != len(xs) for xs in (instances, arms)):
        raise ValueError("Invalid cohort")
    if any(not name or Path(name).name != name or name in {".", ".."} for name in [*instances, *arms]):
        raise ValueError("Invalid stage path")
    total, gaps, cases = Counter(), [], {}
    checks = Counter()
    for instance in instances:
        case = root / instance
        cases[instance] = {}
        try:
            draft_usage, events = stage_events(case / "draft", plan["model"])
            if validate:
                checks.update(check_lookups(events, plan.get("draft_access_context")))
            if not draft_usage.get("usage_complete"):
                gaps.append([instance, "draft", "partial_usage"])
            draft = set(lookup_results(events))
        except (OSError, ValueError, KeyError, TypeError) as error:
            gaps.append([instance, "draft", type(error).__name__])
            continue
        for arm in arms:
            try:
                usage, events = stage_events(case / arm, plan["model"])
                if validate:
                    checks.update(check_lookups(events, plan.get("draft_access_context")))
                counts = profile(usage, events, draft)
            except (OSError, ValueError, KeyError, TypeError) as error:
                gaps.append([instance, arm, type(error).__name__])
                continue
            if not usage.get("usage_complete") or counts["recorded_responses"] != counts["dispatches"]:
                gaps.append([instance, arm, "partial_usage"])
            cases[instance][arm] = counts
            total.update(counts)
    report = {"assigned_stages": len(instances) * len(arms), "totals": total, "gaps": gaps, "cases": cases}
    if validate:
        report["lookup_schema_including_draft"] = checks
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohorts", nargs="+", type=Path)
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--check-lookups",
        action="store_true",
        help="Revalidate draft and refinement lookups with the installed Evalium schemas",
    )
    args = parser.parse_args()
    incomplete = False
    for cohort in args.cohorts:
        report = census(cohort, validate=args.check_lookups)
        if not args.details:
            del report["cases"]
        incomplete |= bool(report["gaps"])
        incomplete |= any(k.endswith(".regressed") for k in report.get("lookup_schema_including_draft", {}))
        print(json.dumps({"cohort": str(cohort), **report}))
    raise SystemExit(int(incomplete))
