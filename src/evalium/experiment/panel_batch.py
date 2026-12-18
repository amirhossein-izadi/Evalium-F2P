"""Resumable, model-free replay on a sealed experiment, one task per PR."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from ..artifacts import sha, write_json
from ..config.arms import generation_arms
from ..orchestration.cohort import cohort_directory
from ..discrimination.automatic import automatic_panel
from ..discrimination.replay import panel_file
from ..observability.journal import worker_digest
from ..research.freeze import read_frozen
from .manifest import Experiment
from .runner import publish_stage


def load_assignment(root):
    manifest = json.loads((root / "experiment.json").read_bytes())
    plan = Experiment.model_validate({k: manifest[k] for k in Experiment.model_fields if k in manifest})
    arms = generation_arms(contrast=plan.contrast != "off", judge=plan.judge,
                           refinement_protocol=plan.refinement_protocol, writer_interventions=plan.writer_interventions)
    frozen = root / "frozen"
    entries = read_frozen(frozen)
    for entry in entries:
        if (entry["instance"] not in plan.instances or entry["model"] not in {m.model for m in plan.models}
                or entry["arm"] not in arms):
            raise ValueError("Frozen candidate outside the assigned experiment")
    return plan, entries, arms


def _identity(root, plan, witnesses, confirmations=None, ranked=False):
    paths = {pr: witnesses / (pr + ".py") for pr in plan.instances}
    if not witnesses.is_dir() or not any(p.is_file() for p in paths.values()):
        raise ValueError("Expected at least one independent <instance>.py witness")
    if any(p.is_symlink() for p in paths.values()):
        raise ValueError("Expected regular witness files")
    settings = {"witness_ranked": ranked}
    if confirmations is not None:
        if not confirmations.is_dir() or confirmations.resolve() == witnesses.resolve():
            raise ValueError("Expected separate confirmation directory")
        hashes = {}
        for pr in paths:
            path = confirmations / (pr + ".py")
            if path.is_symlink():
                raise ValueError("Expected regular confirmation files")
            hashes[pr] = sha(path.read_bytes()) if path.is_file() else None
        settings["confirmations"] = hashes
    return {**settings, "experiment_sha256": sha((root / "experiment.json").read_bytes()),
            "freeze_sha256": sha((root / "frozen/freeze.json").read_bytes()),
            "worker_sha256": worker_digest(),
            "witnesses": {pr: sha(p.read_bytes()) if p.is_file() else None for pr, p in paths.items()}}


def _verify(target, witness_hash, instance, confirmation_hash=None):
    raw = (target / "automatic.json").read_bytes()
    receipt = json.loads((target / "receipt.json").read_bytes())
    panel = target / "automatic/panel.json"
    if receipt != {"instance": instance, "report_sha256": sha(raw), "witness_sha256": witness_hash,
                   "panel_sha256": sha(panel.read_bytes())}:
        raise ValueError(f"Panel checkpoint mismatch for {instance}")
    doc = json.loads(panel.read_bytes())
    panel_file(panel.parent, doc["witness"], witness_hash)
    if doc.get("confirmation_sha256") != confirmation_hash:
        raise ValueError("Panel confirmation mismatch")
    if confirmation_hash:
        panel_file(panel.parent, doc["confirmation"], confirmation_hash)
    for variant in doc["variants"]:
        panel_file(panel.parent, variant["patch"], variant["sha256"])
    report = json.loads(raw)
    if (confirmation_hash and report["status"] not in {"insufficient_proposals", "reference_control_failed"}
            and report.get("confirmation_sha256") != confirmation_hash):
        raise ValueError("Missing confirmation evidence")
    if (doc["witness_sha256"] != witness_hash or doc["instance"] != instance or report["instance"] != instance
            or report.get("panel_sha256", receipt["panel_sha256"]) != receipt["panel_sha256"]):
        raise ValueError(f"Panel provenance mismatch for {instance}")
    return report["status"]


def run_batch(args):
    from ..environments.swebench import require_swebench

    root, output = args.experiment_dir, args.output
    if args.jobs < 1:
        raise ValueError("Expected positive --jobs")
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep assessment outside the frozen experiment")
    plan, entries, _ = load_assignment(root)
    assigned = {e["instance"] for e in entries}
    confirmations = getattr(args, "confirmations", None)
    ranked = getattr(args, "witness_ranked", False)
    identity = _identity(root, plan, args.witnesses, confirmations, ranked)
    require_swebench()

    def process(pr):
        digest = identity["witnesses"][pr]
        if pr not in assigned:
            return "no_candidate"
        if digest is None:
            return "no_witness"
        second = identity.get("confirmations", {}).get(pr)
        if confirmations is not None and second is None:
            return "no_confirmation"
        target = output / "panels" / pr

        def execute(stage):
            witness = args.witnesses / (pr + ".py")
            if sha(witness.read_bytes()) != digest:
                raise ValueError("Witness changed before replay")
            confirmation = confirmations / (pr + ".py") if second else None
            if confirmation and sha(confirmation.read_bytes()) != second:
                raise ValueError("Confirmation changed before replay")
            automatic_panel(SimpleNamespace(confirmation=confirmation, witness_ranked=ranked,
                                            frozen=root / "frozen", instance_id=pr, witness=witness,
                                            output=stage, cache=args.cache, official=True, developer_dataset=None))
            panel = (stage / "automatic/panel.json").read_bytes()
            write_json(stage / "receipt.json", {"instance": pr, "witness_sha256": digest,
                       "panel_sha256": sha(panel), "report_sha256": sha((stage / "automatic.json").read_bytes())})
            _verify(stage, digest, pr, second)

        publish_stage(target, execute)
        return _verify(target, digest, pr, second)

    with cohort_directory(output, args.resume, "assessment.json"):
        path = output / "assessment.json"
        if args.resume and json.loads(path.read_bytes()) != identity:
            raise ValueError("Assessment inputs or replay code changed")
        if not args.resume:
            write_json(path, identity)
        (output / "panels").mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            statuses = dict(zip(plan.instances, pool.map(process, plan.instances), strict=True))
        if identity != _identity(root, plan, args.witnesses, confirmations, ranked):
            raise ValueError("Assessment inputs changed during replay")
        read_frozen(root / "frozen")
        write_json(output / "panel-status.json", statuses)
        return statuses
