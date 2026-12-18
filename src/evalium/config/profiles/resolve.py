"""Expand named or customized profiles before experiment validation."""
from .catalog import ALIASES, PROFILES, PhasedWriter


def _resolve(settings):
    if "writer" in settings:
        if "writer_profile" in settings:
            raise ValueError("Choose writer_profile or [writer], not both")
        policy = PhasedWriter.model_validate(settings.pop("writer"))
        return policy.profile, policy.interventions()

    name = settings.pop("writer_profile")
    if not isinstance(name, str) or ALIASES.get(name, name) not in PROFILES:
        raise ValueError(f"Unknown writer_profile (choose {', '.join(PROFILES)})")
    return name, list(PROFILES[ALIASES.get(name, name)])


def expand_writer_profile(data):
    """Keep explicit flags unchanged for historical studies and ablations."""
    if not isinstance(data, dict) or not {"writer", "writer_profile"}.intersection(data):
        return data
    settings = dict(data)
    name, flags = _resolve(settings)
    fixed = {
        "refinement_protocol": "matched",
        "draft_access_context": "grounded_v3",
        "feedback_policy": "structured",
        "contrast": "off",
        "judge": False,
        "writer_interventions": flags,
    }
    if ALIASES.get(name, name) == "direct-joint-repair-v1":
        # Historical direct joint studies allow matching explicit flags.
        settings.setdefault("calls_per_stage", 3)
    else:
        settings.setdefault("calls_per_stage", 6)
        fixed.update(base_examples=True, prompt_profile="testing")
        if "writer_interventions" in settings:
            raise ValueError("Use writer_interventions alone for ablations, without writer_profile or [writer]")
        if settings.get("evidence_router") is not None:
            raise ValueError("Use explicit interventions for evidence_router experiments")
    for key, value in fixed.items():
        if key in settings and settings[key] != value:
            raise ValueError(f"writer_profile {name} conflicts with {key}")
    return {**settings, **fixed}
