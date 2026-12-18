"""Resolve provider-specific reasoning settings and per-model overrides."""
import json


def normalize_effort(value):
    """Normalize an effort token: None/default = provider default (no override
    sent), none/off = no thinking, anything else is the model's own effort
    name, kept verbatim (vocabulary is per-model, e.g. ultra/xhigh/max)."""
    if value is None:
        return None
    token = str(value).strip()
    lowered = token.lower()
    if lowered == "default":
        return None
    if lowered in {"none", "off"}:
        return "none"
    if not token or any(ch.isspace() for ch in token):
        raise ValueError("effort must be default, none, or a single-token provider effort name")
    return token


def check_effort_supported(model, effort, supported, *, thinking_off_translation=False):
    """Validate effort against the model's catalog vocabulary when it publishes
    one; stay permissive (accept any token) when it does not."""
    if effort is None or (effort == "none" and thinking_off_translation):
        return
    if supported and effort not in supported:
        raise ValueError(f"Unsupported reasoning effort {effort!r} for {model}")


def resolve_effort(model, effort, reasoning, *, thinking_off_translation=False):
    """Resolve the opt-in low-reasoning policy before reserving or dispatching."""
    supported = reasoning.get("effort")
    if effort == "lowest_supported":
        if reasoning.get("supported", True) is True:
            if isinstance(supported, (list, tuple)) and all(isinstance(s, str) for s in supported):
                for level in ("minimal", "low"):
                    if level in supported:
                        return level
        raise ValueError(f"No verified minimal/low reasoning level for {model}; "
                         "choose an explicit effort or default")
    if effort and (reasoning.get("supported") is False or
                   (supported is not None and (not isinstance(supported, (list, tuple))
                                               or not all(isinstance(s, str) for s in supported)))):
        raise ValueError(f"Unsupported reasoning effort {effort!r} for {model}")
    check_effort_supported(model, effort, supported, thinking_off_translation=thinking_off_translation)
    return effort


def _reasoning_overrides(value):
    message = "EVALIUM_REASONING_BY_MODEL must be a JSON object mapping model IDs to effort strings or null"
    try:
        overrides = json.loads(value or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(message) from exc
    if not isinstance(overrides, dict) or any(value is not None and not isinstance(value, str)
                                              for value in overrides.values()):
        raise ValueError(message)
    return overrides
