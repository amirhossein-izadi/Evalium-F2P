"""Validate research conditions and order forks without changing reporting order."""
from .dependencies import HARDENING, QUALITY, REPAIR, SUBMISSION, require
from .writer import validate_hardening

ARMS = ("baseline", "guided")
EXTRA_ARMS = ("guided_refresh", "guided_assertions")


def validate_trial(flags, protocol, arms):
    scenarios = {"scenario_extension", "preserve_on_gain"}.intersection(flags)
    if scenarios and (
        len(scenarios) != 1 or protocol != "matched" or set(arms) != set(ARMS) or len(arms) != 2
        or {"paired_refinement", "check_test", "paired_focus", "coverage_context"}.intersection(flags)
    ):
        raise ValueError("Choose only one of scenario_extension and preserve_on_gain, with matched baseline/guided only")
    if "paired_refinement" not in flags:
        if set(EXTRA_ARMS).intersection(arms):
            raise ValueError("Experimental forks require paired_refinement")
        return
    expected = {*ARMS, *EXTRA_ARMS}
    if (protocol != "matched" or len(arms) != len(expected) or set(arms) != expected
            or "focused_refinement" in flags):
        raise ValueError("paired_refinement requires four full-history matched forks only")


def validate_hardening_arms(flags, protocol, judge, *, arms=None, judge_provider=None):
    """Validate requested arms or check the concrete fork list at agent entry."""
    validate_hardening(flags)
    standalone = "writer_hardening" in flags
    if standalone and (judge or judge_provider is not None):
        if arms is not None:
            raise ValueError("No reviewer allowed for writer_hardening")
        raise ValueError("writer_hardening requires judge = false")
    if arms is not None and ("hardening_control" in arms) != (standalone or "paired_hardening" in flags):
        raise ValueError("paired_hardening requires the hardening_control arm")
    require(flags, HARDENING)
    supported = protocol == "hardening" and (judge or standalone)
    if "adaptive_hardening" in flags and ("hardening_v2" not in flags or (arms is not None and not supported)):
        if arms is not None:
            raise ValueError("adaptive_hardening requires a hardening_v2 judge")
        raise ValueError("adaptive_hardening requires hardening_v2")
    if arms is None and not supported:
        for name in ("hardening_v2", "isolated_assertions"):
            if name in flags:
                raise ValueError(f"{name} requires a hardening judge")


def _validate_protocol(flags, protocol, judge, contrast):
    require(flags, SUBMISSION, REPAIR, QUALITY)
    if "draft_quality" in flags and protocol in {"legacy", "repair_probe"}:
        raise ValueError("draft_quality requires a matched draft budget without another shared repair")
    validate_hardening_arms(flags, protocol, judge)
    if "skip_saturated" in flags and (len(flags) != 1 or judge or contrast or protocol != "legacy"):
        raise ValueError("skip_saturated requires standalone strict baseline/guided selection")
    if "behavioral_selection" in flags and (judge or contrast or protocol != "legacy"):
        raise ValueError("behavioral_selection requires legacy baseline/guided with contrast off")
    if "paired_focus" in flags and (
        {"focused_refinement", "coverage_context"}.intersection(flags)
        or judge or contrast or protocol not in {"legacy", "matched"}
    ):
        raise ValueError("paired_focus requires a full-history guided control and contrast off")


def generation_arms(*, contrast=False, judge=False, refinement_protocol="legacy", writer_interventions=()):
    flags = writer_interventions
    _validate_protocol(flags, refinement_protocol, judge, contrast)
    arms = list(ARMS)
    if refinement_protocol == "historical":
        arms.extend(("repair", "review"))
    if contrast:
        arms.append("contrast")
    if "writer_hardening" in flags:
        arms.append("hardening_control")
    if judge:
        arms.append("judge")
        if "paired_hardening" in flags:
            arms.append("hardening_control")
    if "coverage_context" in flags:
        arms.append("guided_context")
    if "paired_focus" in flags:
        arms.append("guided_focused")
    if "paired_refinement" in flags:
        arms.extend(EXTRA_ARMS)
    validate_trial(flags, refinement_protocol, arms)
    return arms


def execution_order(arms, *, judge, reverse):
    """Return a separate order only for protocols that record counterbalancing."""
    order = arms.copy()
    trial = "guided_refresh" in arms
    paired = next((name for name in ("guided_context", "guided_focused") if name in arms), None)
    if not (trial or paired or "hardening_control" in arms):
        return None
    if reverse:
        if trial:
            order.reverse()
        if paired:
            a, b = order.index("guided"), order.index(paired)
            order[a], order[b] = order[b], order[a]
        if "hardening_control" in arms:
            a, b = order.index("judge" if judge else "guided"), order.index("hardening_control")
            order[a], order[b] = order[b], order[a]
    return order
