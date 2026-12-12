"""Generate, replay, or validate configured SWE-bench development cases."""

import argparse
from pathlib import Path

from ..case import INSTANCE, available_cases

IMAGE = "evalium-dev:py39-pytest835"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".evalium-cache"))
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--instance", choices=available_cases(), default=INSTANCE)
    parser.add_argument("--output", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("pilot", help="Generate and evaluate one test on a development case")
    pilot.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    pilot.add_argument("--secrets-file", type=Path)
    pilot.add_argument("--guided", action="store_true")
    pair = sub.add_parser("pair", help="Compare two revisions of one shared OpenHands draft")
    pair.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    pair.add_argument("--secrets-file", type=Path)
    pair.add_argument("--contrast-mode", choices=["condition", "disagreement"], default="condition")
    pair.add_argument("--contrast", action="store_true", help="Compare three forks including changed-predicate feedback")
    pair.add_argument("--budget-usd", type=float, required=True)
    replay = sub.add_parser("replay", help="Evaluate a saved candidate without calling a model")
    replay.add_argument("candidate", type=Path)
    frozen = sub.add_parser("freeze", help="Verify and freeze completed generation artifacts")
    frozen.add_argument("frozen", type=Path)
    frozen.add_argument("runs", type=Path, nargs="+")
    rescore = sub.add_parser("rescore-panel", help="Regrade recorded variant observations without model calls")
    rescore.add_argument("report", type=Path)
    audit = sub.add_parser("discriminate", help="Replay frozen tests against a calibrated panel of partial fixes")
    auto = sub.add_parser("validate-auto-panel", help="Compare automatic panel recipes against a sealed manual panel")
    propose = sub.add_parser("auto-panel", help="Generate and calibrate a panel for frozen candidates using an independent witness")
    for panel_command in (audit, auto, propose):
        panel_command.add_argument("frozen", type=Path)
        panel_command.add_argument("--developer-dataset", type=Path, help="After freeze, profile original F2P pytest cases on each variant")
        panel_command.add_argument("--official", action="store_true", help="Use the official image used by generation")
    for panel_command in (audit, auto):
        panel_command.add_argument("panel", type=Path)
    propose.add_argument("instance_id")
    propose.add_argument("witness", type=Path)
    compare = sub.add_parser("compare-developer", help="Compare frozen tests with evaluator-only developer tests")
    compare.add_argument("--official", action="store_true", help="Replay on official instance images")
    compare.add_argument("frozen", type=Path)
    compare.add_argument("dataset", type=Path)
    batch_parser = sub.add_parser("batch", help="Preflight a cohort or explicitly enable paired generation")
    batch_parser.add_argument("instances", choices=available_cases(), nargs="+")
    batch_parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    batch_parser.add_argument("--secrets-file", type=Path)
    batch_parser.add_argument("--max-runs", type=int, help="Enable model calls with an explicit session cap")
    batch_parser.add_argument("--budget-usd", type=float, help="Approved estimated budget for the paired cohort")
    sample = sub.add_parser("sample", help="Preregister a fresh repo-stratified cohort from pinned Verified metadata")
    sample.add_argument("--quota", required=True, action="append", metavar="REPO=COUNT")
    sample.add_argument("--seed", required=True)
    sample.add_argument("--prior", required=True, action="extend", nargs="+", type=Path,
                        help="Previous TOML plans or JSON manifests with assigned instance IDs")
    sample.add_argument("--exclude-id", action="append", default=[], help="Also exclude a known Verified instance")
    summary = sub.add_parser("summarize", help="Summarize a completed or interrupted Verified cohort")
    summary.add_argument("cohort", type=Path)
    review = sub.add_parser("review-score", help="Score issue-grounded ratings of the frozen, label-masked packet")
    review.add_argument("experiment_dir", type=Path)
    review.add_argument("ratings", nargs="*", type=Path, help="Omit to inspect pending reviews")
    review.add_argument("--promptfoo-tests", type=Path,
                        help="Export consensus-labelled generated examples as local Promptfoo test cases")
    judge = sub.add_parser("judge", help="Judge a frozen review packet with an isolated LLM")
    judge.add_argument("experiment_dir", type=Path)
    judge.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    judge.add_argument("--secrets-file", type=Path)
    judge.add_argument("--reviewer", default="deepseek-judge")
    judge.add_argument("--budget-usd", type=float)
    judge.add_argument("--tool-choice", choices=["auto", "forced"], default="forced")
    leak = sub.add_parser("leakage-audit", help="Grep generator-visible artifacts for evaluator-only material")
    leak.add_argument("experiment_dir", type=Path)
    experiment = sub.add_parser("experiment", help="Validate a study manifest or execute its full pipeline")
    experiment.add_argument("manifest", type=Path)
    experiment.add_argument("--execute", action="store_true")
    experiment.add_argument("--resume", action="store_true")
    experiment.add_argument("--secrets-file", type=Path)
    experiment.add_argument("--jobs", type=int, help="Parallel PR processes, keeping each PR's arms serial")
    experiment.add_argument("--image-pins", type=Path, help="Recorded instance image identities")
    experiment.add_argument("--selection", type=Path, help="Replay and bind the preregistered sample before generation")
    evaluate = sub.add_parser("evaluate", help="Score one externally supplied test on a Verified instance without a model")
    evaluate.add_argument("instance_id")
    evaluate.add_argument("candidate", type=Path)
    evaluate.add_argument("--image-source", choices=["published", "build"], default="published")
    evaluate.add_argument("--image-policy", choices=["missing", "cached"], default="missing")
    official = sub.add_parser("verified", help="Evaluate on official SWE-bench Verified instance images")
    official.add_argument("instances", nargs="+")
    official.add_argument("--resume", action="store_true", help="Continue the original cohort from its saved checkpoints")
    official.add_argument("--image-source", choices=["published", "build"], default="published")
    official.add_argument("--image-policy", choices=["missing", "cached", "refresh"], default="missing")
    official.add_argument("--pull", action="store_true", help="Refresh the image even if it is cached")
    official.add_argument("--control", type=Path)
    official.add_argument("--generate", action="store_true")
    official.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    official.add_argument("--secrets-file", type=Path)
    official.add_argument("--contrast-mode", choices=["condition", "disagreement"], default="condition")
    official.add_argument("--refinement-protocol", choices=["legacy", "matched", "probe", "repair_probe", "contract", "historical", "hardening"], default="legacy")
    official.add_argument("--draft-access-context", choices=["routes", "observables", "dynamic", "grounded", "grounded_v3"], default=False)
    official.add_argument("--judge", action="store_true", help="Add a same-budget pre-freeze review fork")
    official.add_argument("--contrast", action="store_true", help="Compare three forks including changed-predicate feedback")
    official.add_argument("--budget-usd", type=float)
    for generator in (official, pair, pilot):
        generator.add_argument("--evidence-router", metavar="MODEL",
                               help="Route evidence with a local model or hormouz/~typesafe/jev-latest")
        generator.add_argument("--prompt-profile", choices=["core", "testing"], default="testing",
                               help="Select the shared testing guidance for every arm")
        generator.add_argument("--no-base-examples", dest="base_examples", action="store_false",
                               help="Disable the OpenHands tool for finding examples at the base commit")
    sub.add_parser("doctor", help="Inspect host dependencies, Docker daemon and free cache disk space")
    for name, description in (("status", "Read local experiment operations and token totals"),
                              ("trace-export", "Transfer completed spans to a configured OTLP/HTTP receiver")):
        command = sub.add_parser(name, help=description)
        command.add_argument("experiment_dir", type=Path)
        if name == "trace-export":
            command.add_argument("--backend", choices=("otlp", "langsmith"), default="otlp")
        if name == "status":
            command.add_argument("--timeline", action="store_true", help="Include span IDs, parents and durations")
            command.add_argument("--instance", help="Filter operational measurements by PR")
    return parser
