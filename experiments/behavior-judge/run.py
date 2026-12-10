"""Paired pre-freeze judge study with preregistered, evaluator-only variants."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path

from evalium.agent import generate_pair, select_candidate
from evalium.case import Instance, prepare, sha
from evalium.discrimination.replay import measure, panel_file
from evalium.provider import (
    ITERATIONS_PER_TURN,
    TURNS,
    Provider,
)
from evalium.observability import recording, span
from evalium.results import write_json
from evalium.sandbox import Sandbox
from evalium.study import freeze, read_frozen
from evalium.verified import DATASET_REVISION, load_public

ROOT = Path(__file__).resolve().parents[2]
DESIGN = Path(__file__).with_name("design.json")


def public_instance(spec, public):
    patch = public["patch"].encode()
    if (
        public["base_commit"] != spec["base_commit"]
        or sha(patch) != spec["production_sha256"]
    ):
        raise ValueError("Public dataset drift")
    return Instance(
        spec["instance"],
        public["repo"],
        spec["base_commit"],
        public["problem_statement"],
        DATASET_REVISION,
        spec["archive_sha256"],
        sha(patch),
        spec["preexisting"],
        spec["context"],
        "assertion_failure",
        "AssertionError",
    )


@contextmanager
def study_sandbox(plan, spec, public, instance, cache, pinned=None):
    if plan.get("environment") == "published":
        from evalium.panels import runner, TESTBED_PYTHON
        from evalium.verified import prepare_verified

        with prepare_verified(cache, public, policy="cached", pinned=pinned) as (_, sandbox, _):
            family, command, env = runner(public)
            target, = spec["preexisting"]
            path, test = target.split("::")
            if family != "sympy":
                raise ValueError("This official study uses the SymPy native test runner")
            sandbox.native_panel = {"family": family, "env": env,
                                    "command": [TESTBED_PYTHON, *command, path, "-k", test]}
            yield sandbox
    else:
        with prepare(cache, instance, production_patch=public["patch"].encode()) as case:
            yield Sandbox(case, pinned or spec["image"])


def paired_case(spec, public, plan, provider, root, cache, judge_provider=None):
    target = root / spec["instance"]
    target.mkdir()
    instance = public_instance(spec, public)
    panel_path = ROOT / spec["panel"]
    if sha(panel_path.read_bytes()) != spec["panel_sha256"]:
        raise ValueError("Panel changed since design was fixed")
    panel = json.loads(panel_path.read_bytes())
    panel_file(panel_path.parent, panel["witness"], panel["witness_sha256"])
    for variant in panel["variants"]:
        panel_file(panel_path.parent, variant["patch"], variant["sha256"])
    with study_sandbox(plan, spec, public, instance, cache) as sandbox:
        preflight = [sandbox.observe(side, b"", "panel") for side in ("base", "head")]
        write_json(target / "preflight.json", preflight)
        if not all(r["status"] == "passed" for r in preflight):
            return {"status": "preflight_failed"}
        arms = plan["arms"]
        history = generate_pair(
            sandbox,
            provider,
            target,
            arms=arms,
            judge_provider=judge_provider,
            dispatch_limit=plan["dispatch_limit"],
            draft_dispatch_limit=plan["dispatch_limit"],
            direct_draft=plan["direct_draft"],
            no_provider_reasoning=plan["disable_provider_reasoning"],
        )
        if any(arm not in history for arm in arms):
            return {"status": "no_paired_draft"}
        for arm in arms:
            path = target / arm
            selected, reason = select_candidate(
                history[arm], prefer_revision_on_tie=True
            )
            source = (path / selected["artifact"]).read_bytes()
            if sha(source) != selected["sha256"]:
                raise ValueError("Screened source changed")
            (path / "selected.py").write_bytes(source)
            write_json(
                path / "report.json",
                {
                    "instance": instance.instance_id,
                    "base_commit": instance.base_commit,
                    "dataset_revision": DATASET_REVISION,
                    "image": sandbox.image,
                    "patch_sha256": instance.patch_sha256,
                    "candidate_sha256": sha(source),
                    "generation": {
                        "model": provider.model,
                        "arm": arm,
                        "guided": True,
                        "selection_reason": reason,
                        "artifact": selected["artifact"],
                    },
                },
            )
        frozen = target / "frozen"
        freeze([target / a for a in arms], frozen, cache)
        scored = measure(sandbox, panel_path, frozen, read_frozen(frozen))
        write_json(target / "panel-results.json", scored)
        return {
            "status": scored["status"],
            "arms": {
                c["arm"]: {
                    "candidate_sha256": c["candidate_sha256"],
                    "accepts_controls": c["accepts_controls"],
                    "partial_fix_score": c["partial_fix_score"],
                    "variants": {v: o["outcome"] for v, o in c["variants"].items()},
                    "behavioral_flip": c["reference"]["behavioral_candidate"],
                    "preexisting_pass": c["reference"]["p2p"]["passed"],
                }
                for c in scored["candidates"]
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Override the writer in the recorded design")
    parser.add_argument("--judge-model", help="Use a separate pre-freeze review model")
    parser.add_argument("--design", default=DESIGN, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", default=ROOT / ".evalium-cache", type=Path)
    parser.add_argument("--secrets-file", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.design.read_bytes())
    if args.model:
        plan["model"] = args.model
    if args.judge_model:
        plan["judge_model"] = args.judge_model
    provider = Provider.load(plan["model"], args.secrets_file)
    judge_provider = (Provider.load(plan["judge_model"], args.secrets_file)
                     if plan.get("judge_model") and "judge" in plan["arms"] else None)
    cases = plan["cases"]
    per_call = provider.reserved_cost_usd(1) / (TURNS * ITERATIONS_PER_TURN)
    reservation = (
        len(cases) * (1 + len(plan["arms"])) * plan["dispatch_limit"] * per_call
    )
    if judge_provider:
        judge_rate = judge_provider.reserved_cost_usd(1) / (TURNS * ITERATIONS_PER_TURN)
        reservation += len(cases) * max(0, judge_rate - per_call)
    if reservation > plan["max_reserved_usd"]:
        raise ValueError("Reservation exceeds preregistered cost ceiling")
    rows = load_public(args.cache, [s["instance"] for s in cases])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "design.json", plan)
    results = {
        "design_sha256": sha((args.output / "design.json").read_bytes()),
        "model": provider.model,
        **provider.runtime_settings(),
        "judge_settings": judge_provider.runtime_settings() if judge_provider else provider.runtime_settings(),
        "reserved_usd": reservation,
        "cases": {},
    }

    def run(item):
        spec, public = item
        try:
            with span("instance", instance=spec["instance"], model=provider.model) as fields:
                result = paired_case(spec, public, plan, provider, args.output, args.cache, judge_provider)
                fields["outcome"] = result["status"]
        except Exception as exc:  # noqa: BLE001 - each assigned PR must retain a failure record
            # Transport errors can contain credentials. Persist only the class.
            result = {"status": "execution_error", "error": type(exc).__name__}
            import traceback

            result["location"] = [
                f"{Path(f.filename).name}:{f.lineno}"
                for f in traceback.extract_tb(exc.__traceback__)[-6:]
            ]
        path = args.output / spec["instance"]
        result["usage"] = {}
        for stage in ["draft", *plan["arms"], "judge/reviewer"]:
            usage = path / stage / "usage.json"
            if usage.exists():
                r = json.loads(usage.read_bytes())
                result["usage"][stage] = {
                    "dispatches": r["dispatch_count"],
                    "tokens": r["reported_token_totals"],
                    "estimated_usd": r["estimated_cost_usd_without_cache_discount"],
                }
        print(spec["instance"], result["status"], flush=True)
        return spec["instance"], result

    items = list(zip(cases, rows, strict=True))
    with recording(args.output, assigned=len(items)):
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(copy_context().run, run, item) for item in items]
            for future in futures:
                key, value = future.result()
                results["cases"][key] = value
                write_json(args.output / "results.json", results)
    return int(any(r["status"] != "complete" for r in results["cases"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
