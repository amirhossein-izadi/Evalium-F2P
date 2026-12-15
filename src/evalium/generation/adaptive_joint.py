"""Select the smallest useful repair request from already screened evidence."""


def repair_mode(step):
    if step.get("retry_invalid"):
        return "resubmit"
    joint = step.get("joint", {})
    kind = step["evidence"]["kind"]
    # A runnable checkpoint replaces the broken latest edit as input.
    if step.get("progress", {}).get("restore"):
        kind = "passes_both"
    if not joint:
        return "none"
    if kind in {"passes_both", "attribution"}:
        return "contrast" if joint.get("calls") else "trigger"
    if kind in {"assertion", "assertion_types"} and step.get("observable"):
        if joint.get("calls") and (joint.get("related") or joint.get("defaults")):
            return "contrast"
        return "preserve" if joint.get("related") or joint.get("changed_from_first") else "local"
    return "setup"


def guidance(step, rules):
    mode = step["joint_mode"]
    joint = step.get("joint", {})
    if mode in {"resubmit", "none"}:
        return []
    parts = []
    if mode == "contrast":
        parts.append(rules["contrast"].format(**joint))
        if joint.get("defaults"):
            parts.append(rules["defaults"])
    elif mode in {"local", "setup", "trigger"}:
        parts.append(rules[mode])
    if mode != "setup":
        earlier = joint.get("before_failure", [])
        if earlier:
            parts.append(rules["earlier"].format(lines=earlier))
        failed = step.get("observable", {}).get("line")
        others = [n for n in joint.get("related", []) if n not in earlier and n != failed]
        if others:
            parts.append(rules["related"].format(lines=others))
    if joint.get("changed_from_first"):
        parts.append(rules["changed"].format(lines=joint["changed_from_first"]))
    return parts
