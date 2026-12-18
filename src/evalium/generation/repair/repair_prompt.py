"""Render repair guidance from the evidence recorded for a single attempt."""
import json
import tomllib
from importlib.resources import files

from ...artifacts import sha
from ..prompts.rendering import draft_route_guidance


def final_guidance(evidence, remaining):
    """Classify the real last dispatch before _retry_once caps the SDK turn."""
    if remaining != 1:
        return None
    if evidence["kind"] == "attribution" and evidence.get("exception") in {"TypeError", "AttributeError"}:
        return "last_attribution"
    if evidence.get("revision") == "head" and (
        evidence.get("status") == "load_error" or evidence["kind"] in {"import", "missing_binding", "storage"}
    ):
        return "last_setup"
    return None


def repair_prompt(step, *, restore=None):
    assets = files("evalium.generation.prompts")
    template = tomllib.loads(assets.joinpath("iterative_repair.toml").read_text())
    hints = tomllib.loads(assets.joinpath("failure_repair.toml").read_text())
    evidence = step["evidence"]
    parts = [template["iteration"]]
    if progress := step.get("progress"):
        policy = tomllib.loads(assets.joinpath("repair_progress.toml").read_text())
        parts = [policy["repair"], json.dumps(progress, sort_keys=True)]
        if not progress.get("restore"):
            if site := progress.get("repair_site"):
                parts.append(policy[site["kind"]])
            if info := step.get("setup_import"):
                parts.append(policy["explicit_import"].format(**info))
            if instruction := step.get("final_guidance"):
                parts.append(policy[instruction])
        if "joint" in step or "retry_invalid" in step or evidence["kind"] == "variable_assertion":
            rules = tomllib.loads(assets.joinpath("joint_repair.toml").read_text())
            if "retry_invalid" in step:
                fields = ", ".join(step["retry_invalid"]["fields"]) or "the tool arguments"
                parts.append(rules["retry"].format(fields=fields))
            if evidence["kind"] == "variable_assertion":
                if progress.get("retry_duplicate"):
                    parts.append(policy["duplicate"])
                rule = "revisit" if evidence["revision"] == "head" else "stabilize"
                parts.extend([rules[rule], json.dumps(evidence, sort_keys=True)])
                return "\n".join(parts)
        if "joint_mode" in step and step["joint_mode"] != "fixed":
            from .adaptive_joint import guidance

            adaptive = tomllib.loads(assets.joinpath("adaptive_joint.toml").read_text())
            if "branch_control" in step:
                from .branch_repair import branch_guidance

                rules = tomllib.loads(assets.joinpath("branch_repair.toml").read_text())
                parts.append(branch_guidance(step["branch_control"], rules))
            parts.extend(guidance(step, adaptive))
        elif "joint" in step:
            joint = step["joint"]
            for key, rule in (("check", "pair"), ("defaults", "defaults"), ("before_failure", "earlier"),
                              ("related", "related"), ("changed_from_first", "changed")):
                if joint.get(key):
                    parts.append(rules[rule].format(**joint))
        if blocked := progress.get("blocked_access"):
            parts.append(policy["blocked"])
            if blocked["in_finally"]:
                parts.append(policy["cleanup"])
        if progress.get("empty_test"):
            parts.append(policy["empty_test"])
        if progress.get("retry_duplicate"):
            parts.append(policy["duplicate"])
        if progress.get("retain_trigger"):
            parts.append(assets.joinpath("retain_trigger.md").read_text().strip())
        elif "runnable" in progress:
            parts.append(policy["runnable"])
        if progress.get("restore"):
            if restore is None or sha(restore) != progress["runnable"]:
                raise ValueError("missing or corrupted runnable checkpoint")
            parts.extend([policy["restore"], json.dumps(evidence, sort_keys=True), restore.decode()])
            if route := step.get("route"):
                parts += [draft_route_guidance(contracts="base_api_contracts" in route), json.dumps(route, sort_keys=True)]
            return "\n".join(parts)
        if "recurring_category" in progress:
            parts.append(policy["repeat"])
    if step["after_import"]:
        parts.append(template["imported"])
    route = step.get("route")
    if route is not None:
        parts += [draft_route_guidance(contracts="base_api_contracts" in route), json.dumps(route, sort_keys=True)]
    elif step.get("progress", {}).get("repair_site") and not step.get("observable"):
        parts.append(json.dumps(evidence, sort_keys=True))
    elif hint := step.get("observable"):
        rules = tomllib.loads(assets.joinpath("observable_repair.toml").read_text())
        parts.append(rules["repair"].format(**hint))
        if "producer_line" in hint:
            parts.append(rules["producer"].format(**hint))
        parts.extend([rules[hint["focus"]], json.dumps(evidence, sort_keys=True)])
    else:
        parts += [hints[evidence["kind"]], json.dumps(evidence, sort_keys=True)]
    if scope := step.get("oracle_scope"):
        from ..prompts.rendering import handoff_message

        parts.extend(handoff_message("review_" + kind, line=line) for kind, line in scope.items())
    if probe := step.get("setup_probe"):
        scope = probe["scope"]
        parts.append(template["body_import" if scope == "body_import" else "probe"])
        if "registration_hint" in probe:
            parts.append(template["registration"])
        elif scope in {"import", "body_import"}:
            parts.append(template["imports"] if evidence["kind"] == "relative_import" else template["dependency"])
        observations = probe.get("observed", {})
        outcomes = {r["status"] for r in observations.values()}
        if outcomes == {"setup_ready"} and probe["omitted_guards"]:
            parts.append(template["bootstrap"])
        elif outcomes == {"setup_ready"} and scope == "fixture":
            parts.append(template["body"])
        elif observations.get("head", {}).get("status") == "fixture_failed":
            parts.append(template["fixture"])
        parts.append(json.dumps(probe, sort_keys=True))
    check = step.get("prerequisites")
    if check and check["status"] != "not_applicable":
        parts += [template["tool"], json.dumps(check, sort_keys=True)]
        if check["status"] == "observed_missing_command":
            parts.append(template["observed_missing_command"])
        blockers = {r.get("blocker") for r in check.get("observed", {}).values()}
        for blocker in ("transaction_conflict", "unavailable_fixture"):
            if blocker in blockers:
                parts.append(template[blocker])
    return "\n".join(parts)
