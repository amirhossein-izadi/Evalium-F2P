"""Post-freeze comparison of matched refinement with coverage-blind selection."""
import argparse
import json
from pathlib import Path

from ..artifacts import sha, write_json
from ..config.arms import generation_arms
from ..scoring.coverage import stable_coverage
from ..environments.evidence import replay_options
from ..scoring.evaluation import checked_reference, final_score
from ..generation.candidates.final_selection import qualified
from ..generation.candidates.selection import head_coverage
from ..environments.images import reported_image_pin
from ..leakage.selection import verify_frozen_selections, verify_selection_replays
from ..execution.sandbox import reference_verdict, replay_deadline
from ..research.freeze import read_frozen
from ..research.study import coverage_summary
from ..orchestration.verified import DATASET_REVISION, load_public, prepare_verified


def last_behavioral(rows):
    """Use the last screened flip, or the last attempt when none qualified."""
    return next((row for row in reversed(rows) if row["behavioral_candidate"]), rows[-1])


def _verified_rows(stage, report):
    raw = (stage / "screening.json").read_bytes()
    rows = json.loads(raw)
    protocol = report["generation"]["protocol"]
    if (protocol["arm"] != stage.name or protocol != json.loads((stage / "protocol.json").read_bytes())
            or not rows or rows[0]["sha256"] != protocol["draft_sha256"]):
        raise ValueError("Unbound refinement history")
    verify_selection_replays(stage, rows, enabled=False, expected_preference=True)
    draft = stage.parent / "draft"
    drafts = json.loads((draft / "screening.json").read_bytes())
    if not any({**d, "artifact": rows[0]["artifact"]} == rows[0] for d in drafts):
        raise ValueError("Anchor absent from draft ledger")
    for row in rows:
        obs = row["observations"]
        if (sorted(o["revision"] for o in obs) != ["base", "base", "head", "head"]
                or reference_verdict(obs, None)["behavioral_candidate"] is not row["behavioral_candidate"]):
            raise ValueError("Invalid screening evidence")
    return rows, sha(raw)


def _overlap(left, right, *, alternative="blind"):
    if not qualified(left) or not qualified(right):
        return None
    result = {}
    for metric in ("test_body_changed_lines", "test_body_changed_branches"):
        a, b = [stable_coverage([o for o in score["observations"] if o["revision"] == "head"], metric)
                for score in (left, right)]
        result[metric] = None
        if a is not None and b is not None:
            try:
                # The two sides here are policies, not test origins.
                shared = coverage_summary(a, b)
            except ValueError:
                continue
            result[metric] = {
                name: sum(len(v[key]) for v in shared.values())
                for name, key in (("eligible", "eligible"), ("shared", "shared"),
                                  (alternative + "_only", "generated_only"), ("official_only", "developer_only"))
            }
    return result


def _replay(cache, report, data):
    instance = report["instance"]
    public, = load_public(cache, [instance])
    if (report["dataset_revision"] != DATASET_REVISION or public["base_commit"] != report["base_commit"]
            or sha(public["patch"].encode()) != report["patch_sha256"] or not report.get("preflight_sha256")):
        raise ValueError("Cannot pin the original selection environment")
    with prepare_verified(cache, public, source=report["image_source"], policy="cached",
                          pinned=reported_image_pin([report])) as (_, box, options):
        box.native_panel, = replay_options(box, options, [report])
        replay_deadline(box, [report])
        return final_score(box, data)


def _compare(stage, report, cache, draft):
    rows, digest = _verified_rows(stage, report)
    score = report["score"]
    official = checked_reference(score["observations"], score["p2p"], None)
    if official["behavioral_candidate"] is not score["behavioral_candidate"]:
        raise ValueError("Final observations disagree with selection report")
    result = {"screening_sha256": digest, "draft_sha256": rows[0]["sha256"],
              "official_sha256": report["candidate_sha256"], "official_passed": qualified(official),
              "selection_reason": report["generation"]["selection_reason"],
              "revisions_screened": len(rows) - 1, "blind_passed": None, "coverage": None}
    protocol = report["generation"]["protocol"]
    result["draft_behavioral"] = rows[0]["behavioral_candidate"]
    result["draft_gaps"] = {}
    result["targets_shown"] = {}
    for kind in ("lines", "branches"):
        points = head_coverage(rows[0], branches=kind == "branches")
        result["draft_gaps"][kind] = (len(points[0] - points[1])
                                      if points and result["draft_behavioral"] else None)
        shown = protocol[f"uncovered_changed_{kind}_shown"]
        if shown != (protocol["common_coverage_targets"][kind]["targets"] if stage.name == "guided" else []):
            raise ValueError("Unexpected coverage feedback")
        result["targets_shown"][kind] = len(shown)
    if draft is not None:
        if not draft:
            data = (stage / rows[0]["artifact"]).read_bytes()
            if sha(data) != rows[0]["sha256"]:
                raise ValueError("Draft changed")
            draft.update(sha256=rows[0]["sha256"], score=_replay(cache, report, data))
        if draft["sha256"] != rows[0]["sha256"]:
            raise ValueError("Forks do not share a draft")
        result["draft_coverage"] = _overlap(draft["score"], official, alternative="draft")
    blind = last_behavioral(rows)
    result["has_behavioral_screen"] = blind["behavioral_candidate"]
    result["blind_sha256"] = blind["sha256"]
    if blind["sha256"] == report["candidate_sha256"]:
        result.update(status="same_selection", blind_passed=qualified(official),
                      coverage=_overlap(official, official))
    else:
        data = (stage / blind["artifact"]).read_bytes()
        if sha(data) != blind["sha256"]:
            raise ValueError("Blind candidate changed")
        fresh = _replay(cache, report, data)
        result.update(status="different_replayed", blind_passed=qualified(fresh),
                      coverage=_overlap(fresh, official), replay=fresh)
    return result


def compare_selections(root, cache, *, replay_draft=False):
    """Use only the two actual matched forks; missing assignments remain visible."""
    manifest = json.loads((root / "experiment.json").read_bytes())
    flags = manifest.get("writer_interventions", [])
    if (manifest["refinement_protocol"] != "matched" or manifest["contrast"] != "off" or manifest["judge"]
            or generation_arms(refinement_protocol="matched", writer_interventions=flags) != ["baseline", "guided"]
            or {"qualified_fallback", "behavioral_selection", "preserve_on_gain",
                "scenario_extension"}.intersection(flags)):
        raise ValueError("Expected ordinary matched refinement without derived candidates or fallback")
    frozen = root / "frozen"
    seal = frozen / "freeze.json"
    if seal.is_file() and not seal.is_symlink():
        freeze_digest = sha(seal.read_bytes())
        entries = read_frozen(frozen)
    elif not frozen.exists() and json.loads((root / "results.json").read_bytes())["stage"] == "no_candidates":
        # Preserve assignments even when no completed arm produced a finalist.
        freeze_digest, entries = None, []
    else:
        raise ValueError("Missing freeze for a completed experiment")
    if any(entry["arm"] not in {"baseline", "guided"} for entry in entries):
        raise ValueError("Unexpected arm in matched pair")
    verify_frozen_selections(root, entries)
    reports = {(e["model"], e["instance"], e["arm"]): e for e in entries}
    rows = []
    for model in manifest["models"]:
        for instance in manifest["instances"]:
            arms = {}
            draft = {} if replay_draft else None
            shared = None
            for arm in ("baseline", "guided"):
                entry = reports.get((model["model"], instance, arm))
                if entry is None:
                    arms[arm] = {"status": "not_frozen"}
                    continue
                stage = root / "models" / model["label"] / instance / arm
                raw = (frozen / entry["report"]).read_bytes()
                if sha(raw) != entry["report_sha256"]:
                    raise ValueError("Frozen report changed")
                report = json.loads(raw)
                protocol = report["generation"]["protocol"]
                identity = (protocol["draft_sha256"], protocol["common_coverage_targets"], *(
                    report.get(k) for k in ("base_commit", "patch_sha256", "dataset_revision", "image_source",
                                           "image_id", "image_manifest_digest", "preflight_sha256",
                                           "sandbox_timeout_seconds")
                ))
                if shared is not None and shared != identity:
                    raise ValueError("Forks disagree on the draft, targets or environment")
                shared = identity
                arms[arm] = _compare(stage, report, cache, draft)
            rows.append({"model": model["label"], "instance": instance, "arms": arms,
                         "draft_replay": draft or None})
    if freeze_digest is not None and sha(seal.read_bytes()) != freeze_digest:
        raise ValueError("Freeze changed during replay")
    return {"scope": "postfreeze_selection_only", "freeze_sha256": freeze_digest,
            "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-draft", action="store_true", help="Independently score each shared fork anchor")
    args = parser.parse_args(argv)
    root, output = args.experiment.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(root):
        parser.error("Choose a new output directory outside the experiment")
    result = compare_selections(root, args.cache, replay_draft=args.replay_draft)
    output.mkdir(parents=True)
    write_json(output / "comparison.json", result)


if __name__ == "__main__":
    main()
