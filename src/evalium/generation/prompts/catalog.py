"""Ordered prompt assets. Keep selection independent of intervention input order."""

DRAFT_ACCESS_ASSETS = {
    True: "draft_access.md",
    "routes": "draft_access_routes.md",
    "observables": "draft_access_experimental.md",
    "dynamic": "draft_access_dynamic.md",
    "grounded": "draft_access_grounded.md",
    "grounded_v3": "draft_access_grounded.md",
}

POLICY_ASSETS = (
    ("paired_refinement", "strengthen_assertions.md"),
    ("scenario_extension", "scenario_extension.md"),
    ("isolated_assertions", "isolated_assertions.md"),
    ("final_submission", "final_submission.md"),
    ("hardening_v2", "hardening_v2.md"),
    ("contract_hardening", "contract_challenge.md", "verified_gap.md"),
    ("compact_review", "compact_challenge.md"),
    ("adaptive_hardening", "repair_reference.md"),
    ("deduplicate_submissions", "deduplicate_submissions.md"),
    ("draft_quality", "draft_route.md"),
    ("failure_repair", "failure_repair.toml"),
    ("iterative_repair", "iterative_repair.toml"),
    ("observable_repair", "observable_repair.toml"),
    ("joint_repair", "joint_repair.toml"),
    ("adaptive_joint_repair", "adaptive_joint.toml"),
    ("branch_repair", "branch_repair.toml"),
    ("retain_trigger", "retain_trigger.md"),
    ("explore_draft", "explore_draft.md"),
    ("progress_repair", "repair_progress.toml"),
    ("single_submission", "single_submission.md"),
    ("public_surface", "public_surface.md"),
    ("api_contracts", "api_contracts.md"),
    ("check_test", "check_test.md"),
    ("coverage_context", "coverage_context.md"),
)


def asset_names(profile, protocol, judge, access, flags, semantic_judge, forecast):
    if profile not in {"core", "testing"}:
        raise ValueError(f"Unknown prompt profile: {profile}")
    names = ["messages.toml"]
    if profile == "testing":
        names.append("testing.md")
    if "phased_draft" in flags:
        names.append("handoff.toml")
    if access:
        names.append(DRAFT_ACCESS_ASSETS[access])
    elif protocol == "historical":
        names.append("draft_usage.md")
    if access == "grounded_v3":
        names.extend(["writer_secondary_scenario.md", "writer_triage.toml"])
    if {"paired_focus", "focused_refinement"}.intersection(flags):
        names.append("focused_refinement.md")
    for policy, *assets in POLICY_ASSETS:
        if policy == "compact_review" and "contract_hardening" not in flags:
            continue
        if policy in flags:
            names.extend(assets)
    if forecast:
        names.append("survival_forecast.md")
    if semantic_judge:
        names.extend(["semantic_judge.md", "scenario_checklist.md"])
    if protocol == "repair_probe" or "failure_repair" in flags:
        names.append("shared_repair.md")
    if protocol != "legacy":
        names.append("judge_protocol.toml")
        if judge:
            names.extend(judge_assets(protocol))
    return names


def judge_assets(protocol):
    if protocol in {"hardening", "historical", "contract"}:
        names = ["contract_review.md", "contract_feedback.md"]
        if protocol == "hardening":
            names.append("hardening.md")
        if protocol == "historical":
            names.insert(0, "bug_patterns.toml")
        return names
    if protocol in {"probe", "repair_probe"}:
        return ["executable_review.md"]
    return ["behavior_judge.md"]
