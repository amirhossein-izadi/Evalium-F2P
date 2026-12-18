"""Ordered prerequisites. Each public entry point retains its first-error policy."""

SUBMISSION = (
    ("explore_draft", "iterative_repair"),
    ("native_single_call", "single_submission"),
    ("single_submission", "recover_submissions"),
    ("retain_trigger", "progress_repair"),
    ("restore_teardown", "progress_repair"),
    ("progress_repair", "iterative_repair"),
)
REPAIR = (
    ("branch_repair", "adaptive_joint_repair"),
    ("adaptive_joint_repair", "joint_repair"),
    ("joint_repair", "observable_repair"),
    ("observable_repair", "progress_repair"),
    ("setup_probe", "iterative_repair"),
)
QUALITY = (
    ("prerequisite_checks", "iterative_repair"),
    ("iterative_repair", "failure_repair"),
    ("failure_repair", "draft_quality"),
    ("api_contracts", "draft_quality"),
)
HARDENING = (("contract_hardening", "adaptive_hardening"),)


def require(flags, *groups):
    for rules in groups:
        for option, prerequisite in rules:
            if option in flags and prerequisite not in flags:
                raise ValueError(f"{option} requires {prerequisite}")
