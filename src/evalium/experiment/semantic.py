"""Run optional post-freeze judges in separate output directories."""

from collections import Counter

from ..artifacts import write_json
from ..models.provider import Provider
from ..research.review.packets import score_reviews, validated_packet
from ..research.review.review_checkpoint import reservation


def review_frozen(plan, output, secrets_file):
    from ..research.review.semantic_judge import judge_experiment

    packet, key = validated_packet(output)
    calls = len(packet["problems"]) + len(packet["items"])
    providers = {}
    for judge in plan.semantic_judges:
        settings = judge.settings.model_dump(exclude_none=True) if judge.settings else None
        provider = Provider.load(judge.model, secrets_file, writer_settings=settings)
        reservation(provider, calls, judge.budget_usd)
        providers[judge.label] = provider

    if not (output / "results.json").is_file():
        raise ValueError("Integrated semantic scoring requires experiment results.json")
    ballots, summaries = [], {}
    directory = output / "review" / "judges"
    for judge in plan.semantic_judges:
        destination = directory / judge.label
        result = judge_experiment(output, providers[judge.label], reviewer=judge.reviewer.strip(),
                                  output_dir=destination, budget_usd=judge.budget_usd, tool_choice=judge.tool_choice,
                                  forecast=bool(judge.forecast))
        if result["packet_id"] != key["packet_id"]:
            raise ValueError("Semantic packet changed during review")
        summaries[judge.label] = {k: v for k, v in result.items() if k != "details"}
        ballots.append(destination / "judge-ballot.json")
    scores = score_reviews(output, ballots, aggregation=plan.semantic_aggregation)
    if scores["scope"] != "experiment":
        raise ValueError("Integrated semantic scoring requires experiment results.json")
    counts = Counter(row["decision"] for row in scores["items"].values())
    scores["evidence_origin"] = "model_review"
    write_json(directory / "scores.json", scores)
    return {"status": "needs_adjudication" if set(counts) - {"accepted", "rejected"} else "scored",
            "aggregation": plan.semantic_aggregation, "counts": dict(counts), "judges": summaries,
            "evidence_origin": "model_review", "scores": "review/judges/scores.json",
            "distinct_models": len({j.model for j in plan.semantic_judges}),
            "shared_writer_models": sorted({j.model for j in plan.semantic_judges} & {m.model for m in plan.models})}
