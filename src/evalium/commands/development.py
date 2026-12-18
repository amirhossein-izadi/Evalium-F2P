"""Execute the local pilot, paired generation, or saved-candidate replay."""

import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..repository.case import Instance, prepare
from ..artifacts import sha
from ..scoring.evaluation import final_score
from ..execution.sandbox import Sandbox


def run_development_case(args, parser):
    """Execute the local pilot, pair or saved-candidate replay."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    output = (args.output or Path("runs") / f"{stamp}-{uuid.uuid4().hex[:8]}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    started = time.monotonic()
    instance = Instance.load(args.instance)
    with prepare(args.cache, instance) as case:
        sandbox = Sandbox(case, args.image)
        if args.command == "pair":
            from ..benchmark import run_paired
            from ..models.provider import Provider

            provider = Provider.load(args.model, args.secrets_file)
            reservation = provider.reserved_cost_usd(3 if args.contrast else 2)
            if not math.isfinite(args.budget_usd) or not 0 <= reservation <= args.budget_usd:
                parser.error(f"The estimated pair reservation is ${reservation:.4f}")
            rows = run_paired(sandbox, provider, output, {
                "instance": instance.instance_id, "base_commit": instance.base_commit,
                "dataset_revision": instance.dataset_revision, "image": sandbox.image,
                "image_reference": args.image, "patch_sha256": sha(case.patch.encode()),
            }, contrast=args.contrast, contrast_mode=args.contrast_mode, base_examples=args.base_examples,
               prompt_profile=args.prompt_profile, evidence_router=args.evidence_router)
            return 0 if all(r.get("behavioral_candidate") and r.get("p2p") for r in rows) else 1
        if args.command == "pilot":
            from ..agent import generate, select_candidate
            from ..models.provider import Provider

            provider = Provider.load(args.model, args.secrets_file)
            try:
                attempts = generate(sandbox, provider, output, args.guided, base_examples=args.base_examples,
                                    prompt_profile=args.prompt_profile, evidence_router=args.evidence_router)
            except Exception as exc:  # noqa: BLE001 - provider exceptions may contain request details
                # Provider errors can include HTTP request details. Report the class only.
                output.joinpath("failure.json").write_text(json.dumps({"error": type(exc).__name__}))
                print(f"Agent stopped with {type(exc).__name__} before final scoring.")
                return 1
            if not attempts:
                print("The agent submitted no candidate.")
                return 1
            selected, reason = select_candidate(attempts)
            candidate = (output / selected["artifact"]).read_bytes()
            generation = {"model": args.model, "guided": args.guided, "base_examples": args.base_examples, "evidence_router": args.evidence_router,
                          "prompts": json.loads((output / "prompt-manifest.json").read_bytes()),
                          "selected": selected["artifact"], "selection_reason": reason,
                          "behavior": selected["behavior"]}
        else:
            candidate = args.candidate.read_bytes()
            generation = None

        output.joinpath("selected.py").write_bytes(candidate)
        report = {
            "instance": instance.instance_id, "base_commit": instance.base_commit,
            "dataset_revision": instance.dataset_revision,
            "image": sandbox.image, "image_reference": args.image,
            "patch_sha256": sha(case.patch.encode()), "candidate_sha256": sha(candidate),
            "generation": generation, "score": final_score(sandbox, candidate),
            "seconds": round(time.monotonic() - started, 3),
        }

    output.joinpath("report.json").write_text(json.dumps(report, indent=2))
    passed = report["score"]["behavioral_candidate"] and report["score"]["p2p"]["passed"]
    print("Stable behavioral candidate and P2P passed." if passed else "Candidate did not pass the pilot checks.")
    return 0 if passed else 1
