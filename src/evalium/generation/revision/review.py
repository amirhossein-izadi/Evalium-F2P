"""Charge the independent reviewer to the same stage and save its evidence."""
import json

from .behavior_judge import feedback, review_draft
from ..pipeline.runtime import create_model
from ...models.usage import save_model_usage


def review_feedback(branch, sandbox, provider, draft, arm, output, settings, training=None):
    judge_provider = settings.judge_provider
    protocol = settings.protocol
    writer = branch.agent.llm
    judge = create_model(judge_provider) if judge_provider else writer
    if judge_provider:
        judge._call_limit = 1
    try:
        if training is not None:
            from ..rivals.contract_probe import review_training

            compact = "compact_review" in draft.provenance["writer_interventions"]
            if compact:
                from ..rivals.contract_probe import economical_review

                review = economical_review(judge, judge_provider or provider, training, draft)
            else:
                review = review_training(judge, training, draft)
        elif protocol in {"probe", "repair_probe"}:
            from ..rivals.review_probes import review_with_probe

            review = review_with_probe(judge, sandbox, draft.candidate, draft.source)
        else:
            review = review_draft(judge, sandbox.case.instance.issue, sandbox.case.patch,
                                  draft.source.decode(), contract=protocol in {"contract", "historical", "hardening"},
                                  challenges=draft.challenges if arm == "judge" else ())
    finally:
        if judge_provider:
            review_dir = output / "reviewer"
            review_dir.mkdir()
            save_model_usage(judge, judge_provider, review_dir, [])
            writer._call_limit -= len(judge._dispatches)
    if protocol == "historical":
        review["historical_hypotheses"] = draft.challenges if arm == "judge" else []
    review["model"] = (judge_provider or provider).model
    (output / "behavior-review.json").write_text(json.dumps(review, indent=2) + "\n")
    if training is not None:
        from ..rivals.contract_probe import verified_feedback

        return verified_feedback(review)
    prompt = feedback(review)
    if protocol in {"probe", "repair_probe"} and review["status"] == "gap":
        prompt += "\nThis independent check passed on head and rejected a partial fix the draft accepted:\n" + review["probe"]
    return prompt
