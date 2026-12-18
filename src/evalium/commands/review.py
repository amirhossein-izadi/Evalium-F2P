"""CLI handlers for review. Load the requested subsystem only when invoked."""
import json

from .output import emit_report


def review_score_command(args, parser):
    from ..research.review.packets import score_reviews
    if args.promptfoo_tests and args.output and args.promptfoo_tests.resolve() == args.output.resolve():
        parser.error("Use separate paths for the review report and the Promptfoo cases")
    if args.output and args.output.exists():
        parser.error("Review report output already exists")
    try:
        report = score_reviews(args.experiment_dir, args.ratings, promptfoo_tests=args.promptfoo_tests)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(f"Invalid review evidence: {exc}")
    return emit_report(args.output, report)


def judge_calibration_command(args, parser):
    from ..experiment.judge_calibration import calibrate_judges

    result = calibrate_judges(args.experiment_dir, args.assessment, args.judge_dirs)
    return emit_report(args.output, result)


def judge_command(args, parser):
    from ..models.provider import Provider as JudgeProvider
    from ..research.review.semantic_judge import judge_experiment

    provider = JudgeProvider.load(args.model, args.secrets_file)
    summary = judge_experiment(args.experiment_dir, provider, args.reviewer, output_dir=args.output,
                               budget_usd=args.budget_usd, tool_choice=args.tool_choice, forecast=args.forecast)
    print(json.dumps(summary, indent=2))
    return 0


def leakage_audit_command(args, parser):
    from ..artifacts import write_json
    from ..leakage import audit_experiment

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
