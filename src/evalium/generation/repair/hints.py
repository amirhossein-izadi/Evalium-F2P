"""Enrich a repair step with evidence, without spending a model dispatch."""
from ...artifacts import sha


def add_hints(policy, step, *, reviewer, row, resume, evidence, previous, conversation):
    if policy.scoped_oracle and evidence["kind"] == "passes_both":
        from ..design.oracle_scope import scope_sites

        if sites := scope_sites(reviewer.output, row):
            step["oracle_scope"] = sites
    if policy.observable_repair and resume is None:
        from .observable_repair import observable_hint

        if hint := observable_hint(reviewer.output, row, evidence):
            step["observable"] = hint
    if policy.joint_repair:
        from .joint_repair import joint_hint

        if previous and "invalid_submission" in previous:
            step["retry_invalid"] = previous["invalid_submission"]
        if hint := joint_hint(reviewer.output, reviewer.attempts[0], resume or row, step.get("observable"),
                              evidence=evidence if policy.fixed_joint else None):
            step["joint"] = hint
        if policy.adaptive_joint_repair:
            from .adaptive_joint import repair_mode
            from .branch_repair import branch_control

            if policy.branch_repair and (control := branch_control(step, resume or row, conversation.state.events)):
                step["branch_control"] = control
                step["joint_mode"] = "opposite"
            else:
                step["joint_mode"] = "fixed" if policy.branch_repair and not step.get("retry_invalid") else repair_mode(step)
    if policy.setup_probe and resume is None:
        from ..tools.setup_probe import inspect_setup

        source = (reviewer.output / row["artifact"]).read_bytes()
        if sha(source) != row["sha256"]:
            raise ValueError("setup source digest mismatch")
        probe = inspect_setup(reviewer.sandbox, source.decode(), evidence, row["observations"])
        if probe:
            step["setup_probe"] = probe
