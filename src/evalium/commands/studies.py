"""CLI handlers for studies. Load the requested subsystem only when invoked."""
import json


def prepare_cohort_command(args, parser):
    from ..experiment.preparation import prepare_cohort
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


def sample_command(args, parser):
    from ..research.sampling import sample_verified
    if not args.output:
        parser.error("sample requires --output for the preregistration JSON file")
    try:
        selection = sample_verified(args.cache, args.output, args.quota, args.seed, args.prior, args.exclude_id)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "instances": selection["instances"]}))
    return 0


def evaluate_command(args, parser):
    from ..orchestration.verified import evaluate_submission
    if not args.output:
        parser.error("evaluate requires --output")
    return evaluate_submission(args)


def experiment_command(args, parser):
    from ..experiment.runner import prepare_experiment, run_experiment
    options = dict(seed_pins=args.image_pins, jobs=args.jobs, selection=args.selection)
    if not args.execute:
        if args.resume:
            parser.error("--resume requires --execute")
        plan, _, manifest, _ = prepare_experiment(args.manifest, args.cache, **options)
        if args.explain:
            from ..experiment.explain import describe

            print(json.dumps(describe(plan, manifest), indent=2))
        else:
            print(json.dumps(manifest, indent=2))
        return 0
    if not args.output:
        parser.error("--execute requires --output")
    return run_experiment(args.manifest, args.output, args.cache, args.secrets_file, args.resume, **options)


def verified_command(args, parser):
    from ..orchestration.verified import verified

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


def batch_command(args, parser):
    from ..benchmark import batch

    if not args.output:
        parser.error("batch requires --output")
    return batch(args.instances, args.output, args.cache, args.image, args.model,
                 args.secrets_file, args.max_runs, args.budget_usd)


def freeze_command(args, parser):
    from ..research.freeze import freeze

    freeze(args.runs, args.frozen, args.cache)
    return 0


def compare_developer_command(args, parser):
    from ..research.study import compare_developer

    if not args.output:
        parser.error("compare-developer requires --output")
    compare_developer(args.frozen, args.dataset, args.output, args.cache, args.image, args.official)
    return 0


def matrix_command(args, parser):
    from ..experiment.matrix import command

    return command(args, parser)
