"""Generate, replay, or validate configured SWE-bench development cases."""
import argparse
import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .case import INSTANCE, Instance, available_cases, prepare, sha
from .evaluation import final_score
from .sandbox import Sandbox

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
    leak = sub.add_parser("leakage-audit", help="Grep generator-visible artifacts for evaluator-only material")
    leak.add_argument("experiment_dir", type=Path)
    experiment = sub.add_parser("experiment", help="Validate a study manifest or execute its full pipeline")
    experiment.add_argument("manifest", type=Path)
    experiment.add_argument("--execute", action="store_true")
    experiment.add_argument("--resume", action="store_true")
    experiment.add_argument("--secrets-file", type=Path)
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
    official.add_argument("--draft-access-context", choices=["routes", "observables", "dynamic"], default=False)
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


def main():
    from .environments.swebench import IncompatibleSWEBench

    parser = build_parser()
    args = parser.parse_args()
    try:
        return run_command(args, parser)
    except IncompatibleSWEBench as exc:
        parser.error(str(exc))


def run_command(args, parser):
    if getattr(args, "evidence_router", None) and not args.base_examples:
        parser.error("--evidence-router requires base-example search")

    if args.command == "sample":
        from .sampling import sample_verified
        if not args.output:
            parser.error("sample requires --output for the preregistration JSON file")
        try:
            selection = sample_verified(args.cache, args.output, args.quota, args.seed, args.prior, args.exclude_id)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps({"output": str(args.output), "instances": selection["instances"]}))
        return 0

    if args.command == "doctor":
        from .observability.readiness import readiness
        health = readiness(args.cache)
        print(json.dumps(health, indent=2))
        return 0 if health["ready_for_native_amd64"] else 1
    if args.command in {"status", "trace-export"}:
        from .observability.journal import DATABASE, status
        if not (args.experiment_dir / DATABASE).is_file():
            parser.error("No operational journal in this directory. Use an experiment started with this worker.")
        if args.command == "status":
            print(json.dumps(status(args.experiment_dir, timeline=args.timeline, instance=args.instance), indent=2))
        else:
            from .observability.otlp import export
            print(json.dumps({"exported_spans": export(args.experiment_dir, args.backend)}))
        return 0

    if args.command == "review-score":
        from .review import score_reviews
        if args.promptfoo_tests and args.output and args.promptfoo_tests.resolve() == args.output.resolve():
            parser.error("Use separate paths for the review report and the Promptfoo cases")
        if args.output and args.output.exists():
            parser.error("Review report output already exists")
        report = score_reviews(args.experiment_dir, args.ratings, promptfoo_tests=args.promptfoo_tests)
        if args.output:
            with args.output.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        else:
            print(json.dumps(report, indent=2))
        return 0
    if args.command == "rescore-panel":
        from .discrimination import score_panel

        result = score_panel(json.loads(args.report.read_bytes()))
        if args.output:
            with args.output.open("x") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
        else:
            print(json.dumps(result, indent=2))
        return 0
    if args.command == "judge":
        from .provider import Provider as JudgeProvider
        from .semantic_judge import judge_experiment

        provider = JudgeProvider.load(args.model, args.secrets_file)
        print(json.dumps(judge_experiment(args.experiment_dir, provider, args.reviewer), indent=2))
        return 0
    if args.command == "leakage-audit":
        from .artifacts import write_json
        from .leakage import audit_experiment

        report = audit_experiment(args.experiment_dir)
        write_json(args.experiment_dir / "leakage-audit.json", report)
        print(json.dumps({"status": report["status"], "hits": len(report["hits"]),
                          "scanned_files": report["scanned_files"]}, indent=2))
        return 0 if report["status"] == "clean" else 1
    if args.command == "evaluate":
        from .verified import evaluate_submission
        if not args.output:
            parser.error("evaluate requires --output")
        return evaluate_submission(args)
    if args.command == "experiment":
        from .experiment import load_experiment, run_experiment
        if not args.execute:
            if args.resume:
                parser.error("--resume requires --execute")
            print(json.dumps(load_experiment(args.manifest)[2], indent=2))
            return 0
        if not args.output:
            parser.error("--execute requires --output")
        return run_experiment(args.manifest, args.output, args.cache, args.secrets_file, args.resume)
    if args.command in {"pair", "verified"} and args.contrast_mode != "condition" and not args.contrast:
        parser.error("--contrast-mode disagreement requires --contrast")
    if args.command == "summarize":
        from .results import summarize

        print(json.dumps(summarize(args.cohort), indent=2))
        return 0

    if args.command == "verified":
        from .verified import verified

        if not args.output:
            parser.error("verified requires --output")
        if (args.pull and args.image_policy == "cached") or (args.image_source == "build" and (args.pull or args.image_policy == "refresh")):
            parser.error("Conflicting image provisioning options")
        if args.control and len(args.instances) != 1:
            parser.error("--control requires one instance")
        if args.refinement_protocol in {"probe", "repair_probe", "contract", "historical", "hardening"} and not args.judge:
            parser.error("The selected reviewer protocol requires --judge")
        if (args.contrast or args.judge or args.draft_access_context or args.refinement_protocol != "legacy") and not args.generate:
            parser.error("Generation options require --generate")
        if args.draft_access_context and not args.base_examples:
            parser.error("Draft access context requires base examples")
        return verified(args, args.output)

    if args.command == "batch":
        from .benchmark import batch

        if not args.output:
            parser.error("batch requires --output")
        return batch(args.instances, args.output, args.cache, args.image, args.model,
                     args.secrets_file, args.max_runs, args.budget_usd)

    if args.command == "discriminate":
        from .discrimination import discriminate

        if not args.output:
            parser.error("discriminate requires --output")
        return discriminate(args)

    if args.command in {"validate-auto-panel", "auto-panel"}:
        from .discrimination.automatic import automatic_panel, validate_automatic_panel

        if not args.output:
            parser.error(f"{args.command} requires --output")
        evaluate = automatic_panel if args.command == "auto-panel" else validate_automatic_panel
        return evaluate(args)

    if args.command == "freeze":
        from .study import freeze

        freeze(args.runs, args.frozen, args.cache)
        return 0
    if args.command == "compare-developer":
        from .study import compare_developer

        if not args.output:
            parser.error("compare-developer requires --output")
        compare_developer(args.frozen, args.dataset, args.output, args.cache, args.image, args.official)
        return 0

    return run_development_case(args, parser)


def run_development_case(args, parser):
    """Execute the local pilot, pair or saved-candidate replay."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    output = (args.output or Path("runs") / f"{stamp}-{uuid.uuid4().hex[:8]}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    started = time.monotonic()
    instance = Instance.load(args.instance)
    with prepare(args.cache, instance) as case:
        sandbox = Sandbox(case, args.image)
        if args.command == "pair":
            from .benchmark import run_paired
            from .provider import Provider

            provider = Provider.load(args.model, args.secrets_file)
            reservation = provider.reserved_cost_usd(3 if args.contrast else 2)
            if not math.isfinite(args.budget_usd) or not 0 <= reservation <= args.budget_usd:
                parser.error(f"The estimated pair reservation is ${reservation:.4f}")
            rows = run_paired(sandbox, provider, output, {
                "instance": instance.instance_id, "base_commit": instance.base_commit,
                "dataset_revision": instance.dataset_revision, "image": sandbox.image,
                "image_reference": args.image, "patch_sha256": sha(case.patch.encode()),
            }, contrast=args.contrast, contrast_mode=args.contrast_mode, base_examples=args.base_examples,
               prompt_profile=args.prompt_profile, evidence_router=args.evidence_router)
            return 0 if all(r.get("behavioral_candidate") and r.get("p2p") for r in rows) else 1
        if args.command == "pilot":
            from .agent import generate, select_candidate
            from .provider import Provider

            provider = Provider.load(args.model, args.secrets_file)
            try:
                attempts = generate(sandbox, provider, output, args.guided, base_examples=args.base_examples,
                                    prompt_profile=args.prompt_profile, evidence_router=args.evidence_router)
            except Exception as exc:  # noqa: BLE001 - provider exceptions may contain request details
                # Provider errors can include HTTP request details. Report the class only.
                output.joinpath("failure.json").write_text(json.dumps({"error": type(exc).__name__}))
                print(f"Agent stopped with {type(exc).__name__} before final scoring.")
                return 1
            if not attempts:
                print("The agent submitted no candidate.")
                return 1
            selected, reason = select_candidate(attempts)
            candidate = (output / selected["artifact"]).read_bytes()
            generation = {"model": args.model, "guided": args.guided, "base_examples": args.base_examples, "evidence_router": args.evidence_router,
                          "prompts": json.loads((output / "prompt-manifest.json").read_bytes()),
                          "selected": selected["artifact"], "selection_reason": reason,
                          "behavior": selected["behavior"]}
        else:
            candidate = args.candidate.read_bytes()
            generation = None

        output.joinpath("selected.py").write_bytes(candidate)
        report = {
            "instance": instance.instance_id, "base_commit": instance.base_commit,
            "dataset_revision": instance.dataset_revision,
            "image": sandbox.image, "image_reference": args.image,
            "patch_sha256": sha(case.patch.encode()), "candidate_sha256": sha(candidate),
            "generation": generation, "score": final_score(sandbox, candidate),
            "seconds": round(time.monotonic() - started, 3),
        }

    output.joinpath("report.json").write_text(json.dumps(report, indent=2))
    passed = report["score"]["behavioral_candidate"] and report["score"]["p2p"]["passed"]
    print("Stable behavioral candidate and P2P passed." if passed else "Candidate did not pass the pilot checks.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
