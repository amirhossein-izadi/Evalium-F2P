"""CLI handlers for operations. Load the requested subsystem only when invoked."""
import json


def doctor_command(args, parser):
    from ..observability.readiness import readiness
    health = readiness(args.cache)
    print(json.dumps(health, indent=2))
    return 0 if health["ready_for_native_amd64"] else 1


def journal(args, parser):
    from ..observability.journal import DATABASE, status
    if not (args.experiment_dir / DATABASE).is_file():
        parser.error("No operational journal in this directory. Use an experiment started with this worker.")
    if args.command == "status":
        print(json.dumps(status(args.experiment_dir, timeline=args.timeline, instance=args.instance), indent=2))
    else:
        from ..observability.otlp import export
        print(json.dumps({"exported_spans": export(args.experiment_dir, args.backend)}))
    return 0


def summarize_command(args, parser):
    from ..results import summarize

    print(json.dumps(summarize(args.cohort), indent=2))
    return 0
