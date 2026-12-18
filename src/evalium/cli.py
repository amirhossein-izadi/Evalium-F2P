"""Generate, replay, or validate configured SWE-bench development cases."""

from .commands import operations, panels, review, studies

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


HANDLERS = {
    "prepare-cohort": studies.prepare_cohort_command,
    "sample": studies.sample_command,
    "matrix": studies.matrix_command,
    "experiment": studies.experiment_command,
    "verified": studies.verified_command,
    "batch": studies.batch_command,
    "evaluate": studies.evaluate_command,
    "freeze": studies.freeze_command,
    "compare-developer": studies.compare_developer_command,
    "doctor": operations.doctor_command,
    "status": operations.journal,
    "trace-export": operations.journal,
    "summarize": operations.summarize_command,
    "review-score": review.review_score_command,
    "judge-calibration": review.judge_calibration_command,
    "judge": review.judge_command,
    "leakage-audit": review.leakage_audit_command,
    "rescore-panel": panels.rescore_panel_command,
    "discriminate": panels.discriminate_command,
    "panel-summary": panels.panel_summary_command,
    "panel-batch": panels.panel_batch_command,
    "validate-auto-panel": panels.automatic_panel_command,
    "auto-panel": panels.automatic_panel_command,
}


def run_command(args, parser):
    if getattr(args, "evidence_router", None) and not args.base_examples:
        parser.error("--evidence-router requires base-example search")
    if args.command in {"pair", "verified"} and args.contrast_mode != "condition" and not args.contrast:
        parser.error("--contrast-mode disagreement requires --contrast")
    handler = HANDLERS.get(args.command, run_development_case)
    return handler(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
