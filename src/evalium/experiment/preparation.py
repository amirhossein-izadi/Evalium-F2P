"""Plan a cohort from an archive without running models or scoring candidates."""
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

from ..artifacts import sha
from ..research.cohort_screen import prepare
from ..research.sampling import prior_instances, sample_verified, write_once
from .manifest import Experiment
from .runner import prepare_experiment

_ROLES = {
    "selection.json": "assigned", "design.json": "assigned", "experiment.json": "assigned",
    "cohort.json": "assigned", "history.json": "prior", "panel.json": "panel",
    "freeze.json": "frozen", "result.json": "result_record", "summary.json": "summary_record",
}
_SKIP = {".git", ".venv", "workspace", "trajectory", ".evalium-cache", "__pycache__"}


def _members(document):
    if isinstance(document, dict):
        for key in ("instances", "cases", "chosen", "history", "rows"):
            if isinstance(document.get(key), list):
                return document[key]
        return [document]
    if isinstance(document, list):
        return document
    raise ValueError("Invalid archive manifest")


def _instance(row):
    if isinstance(row, str):
        return row
    if isinstance(row, dict):
        return row.get("instance") or row.get("instance_id") or row.get("pr")
    return None


def _raise(error):
    raise error


def collect_history(roots, priors=()):
    """Evidence of assignment alone is never labeled as completed evaluation."""
    evidence = defaultdict(set)
    sources, gaps = [], []
    for index, root in enumerate(roots):
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Expected a real archive directory: {root}")
        for directory, children, names in os.walk(root, onerror=_raise):
            here = Path(directory)
            children[:] = sorted(d for d in children if d not in _SKIP and not (here / d).is_symlink())
            for name in sorted(_ROLES.keys() & set(names)):
                path = here / name
                ref = {"archive": index, "path": path.relative_to(root).as_posix()}
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Cannot verify archive file: {path}")
                raw = path.read_bytes()
                try:
                    rows = _members(json.loads(raw))
                except ValueError as exc:
                    raise ValueError(f"Invalid archive metadata: {path}") from exc
                ids = set()
                missing = False
                for row in rows:
                    instance = _instance(row)
                    if not isinstance(instance, str) or not instance:
                        if name not in ("result.json", "summary.json"):
                            raise ValueError(f"Unrecognized assignment in {path}")
                        missing = True
                        continue
                    ids.add(instance)
                if missing:
                    gaps.append(ref)
                if ids:
                    sources.append({**ref, "sha256": sha(raw), "instances": sorted(ids)})
                    for instance in ids:
                        evidence[instance].add(_ROLES[name])
    for path in priors:
        source = prior_instances(path)
        sources.append(source)
        for instance in source["instances"]:
            evidence[instance].add("prior")
    if not evidence:
        raise ValueError("No prior assignments found. Check archive roots and explicit priors.")
    return {"instances": sorted(evidence), "evidence": {k: sorted(evidence[k]) for k in sorted(evidence)},
            "sources": sources, "unattributed_records": gaps,
            "scope": "Recognized archive files and explicit priors only. Freshness is not certified."}


def _toml(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def prepare_cohort(output, cache, *, archives, priors, template, quotas, seed, jobs, panel_per_repo):
    """Keep exclusions separate from outcomes. Publication is exclusive."""
    if output.exists():
        raise FileExistsError(output)
    raw = template.read_bytes()
    settings = tomllib.loads(raw.decode())
    if settings.get("panels"):
        raise ValueError("Remove instance-specific panels from the template")
    history = collect_history(archives, priors)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary)
        prior = staged / "history.json"
        write_once(prior, history)
        selection = staged / "selection.json"
        sample = sample_verified(cache, selection, quotas, seed, [prior], [])
        plan = Experiment.model_validate({**settings, "instances": sample["instances"]})
        manifest = staged / "plan.toml"
        manifest.write_text("".join(f"{k} = {_toml(v)}\n" for k, v in plan.model_dump(exclude_none=True).items()))
        checked, _, _, _ = prepare_experiment(manifest, cache, jobs=jobs, selection=selection)
        if checked != plan:
            raise ValueError("Generated plan changed during serialization")
        packet = prepare(selection, cache, panel_per_repo)
        write_once(staged / "screening.json", packet)
        report = {"status": "candidate_only", "assigned": len(plan.instances), "jobs": jobs,
                  "prior_count": len(history["instances"]), "unattributed_records": len(history["unattributed_records"]),
                  "template_sha256": sha(raw), "image_pinning": "at_provisioning",
                  "sha256": {p.name: sha(p.read_bytes()) for p in sorted(staged.iterdir())}}
        write_once(staged / "preparation.json", report)
        output.mkdir()
        for path in sorted(staged.iterdir(), key=lambda p: p.name == "preparation.json"):
            os.link(path, output / path.name)
    return report
