"""CLI handlers for panels. Load the requested subsystem only when invoked."""
import json

from .output import emit_report


def rescore_panel_command(args, parser):
    from ..discrimination import score_panel

    result = score_panel(json.loads(args.report.read_bytes()))
    return emit_report(args.output, result)


def discriminate_command(args, parser):
    from ..discrimination import discriminate

    if not args.output:
        parser.error("discriminate requires --output")
    return discriminate(args)


def panel_summary_command(args, parser):
    from ..experiment.panel_report import publish_report

    print(json.dumps(publish_report(args.experiment_dir, args.assessment_dir), indent=2))
    return 0


def panel_batch_command(args, parser):
    from ..experiment.panel_report import publish_report
    from ..experiment.panel_batch import run_batch

    if not args.output:
        parser.error("panel-batch requires --output")
    statuses = run_batch(args)
    print(json.dumps(publish_report(args.experiment_dir, args.output), indent=2))
    return 0 if all(value == "complete" for value in statuses.values()) else 1


def automatic_panel_command(args, parser):
    from ..discrimination.automatic import automatic_panel, validate_automatic_panel

    if not args.output:
        parser.error(f"{args.command} requires --output")
    evaluate = automatic_panel if args.command == "auto-panel" else validate_automatic_panel
    return evaluate(args)
