"""One predeclared writer matrix per Verified PR, with separate provider budgets."""
import json
import math
import tomllib
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from ..artifacts import sha, write_json
from ..config.matrix import WriterMatrix
from ..generation.pipeline.matrix import implementation_pins, resolve
from ..models.provider import Provider
from .model_settings import ModelRun


class MatrixCohort(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[2]
    instances: tuple[str, ...] = Field(min_length=1)
    models: tuple[ModelRun, ...] = Field(min_length=1)
    matrix: WriterMatrix
    counterbalance: StrictBool = False
    image_source: Literal["published", "build"] = "published"
    image_policy: Literal["missing", "cached", "refresh"] = "missing"
    sandbox_timeout_seconds: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode="after")
    def check(self):
        if (len(set(self.instances)) != len(self.instances)
                or any(not v or v.startswith(".") or Path(v).name != v for v in self.instances)):
            raise ValueError("Invalid or duplicate instance")
        labels = {m.label for m in self.models}
        if len(labels) != len(self.models) or labels != {v.provider for v in self.matrix.variants}:
            raise ValueError("Bind each requested provider exactly once")
        for row in self.matrix.variants:
            resolve(row)
        return self

    def order(self, index):
        labels = [v.label for v in self.matrix.variants]
        return labels[::-1] if self.counterbalance and index % 2 else labels

    def ceilings(self):
        # Reserve the independent upper bound. Early stops and sharing never
        # grant extra dispatches to another variant or another instance.
        calls = Counter()
        for v in self.matrix.variants:
            calls[v.provider] += len(self.instances) * (1 + len(v.arms)) * v.calls_per_stage
        return dict(calls)

    def describe(self):
        return {"config": self.model_dump(mode="json"), "dispatch_ceiling": self.ceilings(),
                "paths": {name: self.matrix.explain(self.order(i)) for i, name in enumerate(self.instances)}}

    def spec(self, pins, jobs):
        return {"matrix": self.model_dump(mode="json"), "jobs": jobs, "initial_image_pins": pins,
                "arms": [f"{v.label}/{arm}" for v in self.matrix.variants for arm in v.arms],
                "prompts": {v.label: resolve(v)[2] for v in self.matrix.variants},
                "matrix_implementation": {**implementation_pins(), "experiment/matrix.py": sha(Path(__file__).read_bytes())}}

    def providers(self, secrets_file):
        providers, settings, reserved = {}, {}, {}
        calls = self.ceilings()
        for m in self.models:
            writer = m.writer_settings.model_dump(exclude_none=True) if m.writer_settings else None
            provider = Provider.load(m.model, secrets_file, writer_settings=writer)
            cost = provider.reserved_dispatch_cost_usd(calls[m.label])
            if not math.isfinite(cost) or not 0 <= cost <= m.budget_usd:
                raise ValueError(f"{m.label} requires a reservation of ${cost:.6f} for the full cohort")
            providers[m.label] = provider
            settings[m.label] = {"runtime": provider.runtime_settings(), "pricing": provider.pricing,
                                 "api_mode": provider.api_mode}
            reserved[m.label] = cost
        return providers, settings, reserved


def generate_case(study, sandbox, providers, output, provenance, *, preflight_head):
    from ..agent import generate_design_comparison
    from ..benchmark import score_forks
    from ..leakage.matrix import verify_matrix

    instance = provenance["instance"]
    histories = generate_design_comparison(
        sandbox, providers, output, manifest=study.matrix, preflight_head=preflight_head,
        order=study.order(study.instances.index(instance)))
    receipt = json.loads((output / "comparison.json").read_bytes())
    rows = []
    for v in study.matrix.variants:
        folder = output / "variants" / v.label
        if not histories[v.label]:
            status = receipt["branches"][v.label]["status"]
            results = [{"arm": arm, "status": status} for arm in v.arms]
        else:
            results = score_forks(sandbox, providers[v.provider].model, folder,
                                  {**provenance, "variant": v.label}, list(v.arms), histories[v.label],
                                  matched=True, contrast=False, refinement_protocol="matched",
                                  writer_interventions=v.writer_interventions, base_examples=v.base_examples)
        rows.extend({**r, "arm": f"{v.label}/{r['arm']}"} for r in results)
    if all(r["status"] == "evaluated" for r in rows):
        verify_matrix(output, [], json.loads((output / "comparison-manifest.json").read_bytes()))
    write_json(output / "pair.json", {"instance": instance, "runs": rows,
                                     "comparison_sha256": sha((output / "comparison.json").read_bytes())})
    return rows


def command(args, parser):
    from ..orchestration.verified import verified
    from .parallel import parallel_rows
    from .runner import _pin_identity

    try:
        study = MatrixCohort.model_validate(tomllib.loads(args.manifest.read_text()))
        if args.jobs < 1:
            raise ValueError("jobs must be positive")
        pins = {}
        if args.image_pins:
            data = json.loads(args.image_pins.read_bytes())
            if not isinstance(data, dict) or not set(study.instances) <= data.keys():
                raise ValueError("Image pins must cover every assigned instance")
            pins = {k: data[k] for k in study.instances}
            for pin in pins.values():
                _pin_identity(pin)
        if not args.execute:
            if args.resume:
                raise ValueError("--resume requires --execute")
            print(json.dumps(study.describe(), indent=2))
            return 0
        if not args.output:
            raise ValueError("matrix --execute requires --output")
        options = SimpleNamespace(
            matrix_study=study, initial_pins=pins, jobs=args.jobs, instances=list(study.instances),
            cache=args.cache, secrets_file=args.secrets_file, resume=args.resume, image_source=study.image_source,
            image_policy=study.image_policy, sandbox_timeout_seconds=study.sandbox_timeout_seconds,
            generate=True, control=None, pull=False, contrast=False, prompt_profile="testing",
            base_examples=True, model=None, budget_usd=sum(m.budget_usd for m in study.models),
            refinement_protocol="matched")
        schedule = partial(parallel_rows, jobs=args.jobs) if args.jobs > 1 else None
        return verified(options, args.output, schedule=schedule)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
