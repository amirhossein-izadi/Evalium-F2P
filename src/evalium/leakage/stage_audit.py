"""Verify stage evidence and its links to the shared draft."""
from .adaptive import verify_adaptive
from .previews import _preview_event_ids, _verify_previews
from .recoveries import verify_recoveries
from .selection import verify_selection_replays
from .traces import _json, _verify_public_history, _verify_trace


def _stage_errors(root, case, stages, no_draft, *, instance=None, refinement_protocol=None,
                  expected_preference=None, writer_flags=()):
    problems = []
    draft_previews = frozenset()
    for name in stages:
        stage = case / name
        try:
            usage = _json(stage / "usage.json")
            protocol = _json(stage / "protocol.json") if name != "draft" else {}
            if name in {"judge", "hardening_control"} and "adaptive_hardening" in writer_flags:
                if (refinement_protocol != "hardening" or "adaptive_hardening" not in protocol["writer_interventions"]
                        or ("contract_hardening" in writer_flags) != ("contract_hardening" in protocol["writer_interventions"])
                        or _json(stage / "report.json")["generation"]["protocol"] != protocol):
                    raise ValueError("Unexpected adaptive protocol")
                verify_adaptive(stage, protocol, usage, _json(stage / "hardening.json"))
                if not usage["dispatch_count"]:
                    if "public_surface" in writer_flags:
                        _verify_public_history(stage, _json(stage / "screening.json"))
                    continue
            if "skip_reason" in protocol:
                from .saturation import verify_skipped_stage

                if expected_preference is not False or refinement_protocol != "legacy":
                    raise ValueError("Unexpected skipped refinement")
                verify_skipped_stage(stage, protocol, usage)
                continue
            traces = _verify_trace(stage, usage)
            if name == "draft":
                from .handoff import verify_handoff

                verify_handoff(stage, usage, traces, enabled="phased_draft" in writer_flags, flags=writer_flags)
            if "recover_submissions" in writer_flags:
                verify_recoveries(usage, traces, single="single_submission" in writer_flags)
            elif "submission_recoveries" in usage:
                raise ValueError("unexpected submission recovery ledger")
            inherited = frozenset()
            if name == "draft":
                draft_previews = _preview_event_ids(traces)
            elif protocol.get("revision_context") != "focused":
                inherited = draft_previews
            _verify_previews(stage, usage["sdk_turns"], traces, inherited, instance=instance)
            if name != "draft":
                if (protocol["arm"] != name or
                        usage["sdk_turns"][-1]["conversation_id"] != protocol["revision_conversation"]):
                    raise ValueError("arm and conversation disagree")
                (stage / "selected.py").stat()
                if name in {"judge", "review"}:
                    _json(stage / "behavior-review.json")
            if name != "draft" or not no_draft:
                entries = _json(stage / "screening.json")
                if not entries:
                    raise ValueError("missing screening observations")
                if "public_surface" in writer_flags:
                    _verify_public_history(stage, entries)
                else:
                    for row in entries:
                        (stage / row["artifact"]).stat()
                if name != "draft":
                    if "paired_refinement" in writer_flags:
                        from .refinement_trial import verify_continuation

                        if _json(stage / "report.json")["generation"]["protocol"] != protocol:
                            raise ValueError("Inconsistent paired refinement protocol")
                        verify_continuation(name, protocol, usage, entries, traces)
                    behavioral = "behavioral_selection" in protocol.get("writer_interventions", [])
                    hardening = name in {"judge", "hardening_control"} and refinement_protocol == "hardening"
                    enabled = behavioral or "qualified_fallback" in protocol.get("writer_interventions", []) and not hardening
                    try:
                        verify_selection_replays(stage, entries, enabled=enabled, behavioral=behavioral, hardening=hardening,
                                                 expected_preference=expected_preference, instance=instance)
                        # Selection verification checks artifact paths and hashes before reconstruction.
                        if "preserve_on_gain" in writer_flags:
                            from .scenario import verify_preservation

                            verify_preservation(stage, entries)
                        if "scenario_extension" in writer_flags:
                            from .scenario import verify_extension

                            verify_extension(stage, protocol, entries, usage["sdk_turns"], traces)
                    except ValueError as exc:
                        problems.append(f"{stage.relative_to(root)}: {exc}")
        except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            problems.append(f"{stage.relative_to(root)}: {type(exc).__name__}")
    return problems
