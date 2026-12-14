"""Generate, replay, or validate configured SWE-bench development cases."""

import json

from .commands.arguments import IMAGE as IMAGE, build_parser
from .commands.development import run_development_case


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

    if args.command == "prepare-cohort":
        from .experiment.preparation import prepare_cohort
        if not args.output:
            parser.error("prepare-cohort requires --output for a new directory")
        try:
            report = prepare_cohort(args.output, args.cache, archives=args.archive, priors=args.prior,
                                    template=args.template, quotas=args.quota, seed=args.seed,
                                    jobs=args.jobs, panel_per_repo=args.panel_per_repo)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return 0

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
        try:
            report = score_reviews(args.experiment_dir, args.ratings, promptfoo_tests=args.promptfoo_tests)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(f"Invalid review evidence: {exc}")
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
    if args.command == "judge-calibration":
        from .experiment.judge_calibration import calibrate_judges

        result = calibrate_judges(args.experiment_dir, args.assessment, args.judge_dirs)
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
        summary = judge_experiment(args.experiment_dir, provider, args.reviewer, output_dir=args.output,
                                   budget_usd=args.budget_usd, tool_choice=args.tool_choice, forecast=args.forecast)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "leakage-audit":
        from .artifacts import write_json
        from .leakage import audit_experiment

        if args.developer_dataset is not None and (
            not args.output or args.output.resolve().is_relative_to(args.experiment_dir.resolve())
        ):
            parser.error("Use a separate --output file for the independent developer scan")
        report = audit_experiment(args.experiment_dir, cache=args.cache, developer_dataset=args.developer_dataset)
        write_json(args.output or args.experiment_dir / "leakage-audit.json", report)
        print(json.dumps({"status": report["status"], "hits": len(report["hits"]),
                          "public_source_matches": len(report["public_source_matches"]),
                          "scanned_files": report["scanned_files"]}, indent=2))
        return 0 if report["status"] == "clean" else 1
    if args.command == "evaluate":
        from .verified import evaluate_submission
        if not args.output:
            parser.error("evaluate requires --output")
        return evaluate_submission(args)
    if args.command == "experiment":
        from .experiment.runner import prepare_experiment, run_experiment
        options = dict(seed_pins=args.image_pins, jobs=args.jobs, selection=args.selection)
        if not args.execute:
            if args.resume:
                parser.error("--resume requires --execute")
            print(json.dumps(prepare_experiment(args.manifest, args.cache, **options)[2], indent=2))
            return 0
        if not args.output:
            parser.error("--execute requires --output")
        return run_experiment(args.manifest, args.output, args.cache, args.secrets_file, args.resume, **options)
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

    if args.command == "panel-summary":
        from .experiment.panel_report import publish_report

        print(json.dumps(publish_report(args.experiment_dir, args.assessment_dir), indent=2))
        return 0

    if args.command == "panel-batch":
        from .experiment.panel_report import publish_report
        from .experiment.panel_batch import run_batch

        if not args.output:
            parser.error("panel-batch requires --output")
        statuses = run_batch(args)
        print(json.dumps(publish_report(args.experiment_dir, args.output), indent=2))
        return 0 if all(value == "complete" for value in statuses.values()) else 1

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


if __name__ == "__main__":
    raise SystemExit(main())
