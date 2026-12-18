"""Preregister a repo-stratified Verified cohort using instance identifiers only."""
import json
import os
from collections import defaultdict
from importlib.resources import files
from tempfile import NamedTemporaryFile
import tomllib

from ..repository.case import available_cases, fetch
from ..artifacts import sha
from ..orchestration.verified import DATASET_REVISION, DATASET_URL, VERIFIED_PARQUET_SHA256


def quotas_by_repo(specifications):
    quotas = {}
    for specification in specifications:
        repo, separator, count = specification.partition("=")
        if not separator or not repo or not count.isascii() or not count.isdigit() or int(count) < 1:
            raise ValueError(f"Expected a positive quota such as django/django=2, got {specification!r}")
        if repo in quotas:
            raise ValueError(f"Duplicate quota for {repo}")
        quotas[repo] = int(count)
    return quotas


def prior_instances(path):
    """Use assignments, including failed or unstarted PRs, from a previous run or plan."""
    body = path.read_bytes()
    if path.suffix == ".toml":
        plan = tomllib.loads(body.decode())
    elif path.suffix == ".json":
        plan = json.loads(body)
    else:
        raise ValueError(f"Expected a TOML plan or JSON cohort manifest: {path}")
    ids = plan.get("instances") if isinstance(plan, dict) else None
    if ids is None and isinstance(plan, dict):
        if path.name == "design.json" and isinstance(plan.get("cases"), list):
            ids = [row.get("instance") if isinstance(row, dict) else None for row in plan["cases"]]
        elif path.name == "panel.json" and "instance" in plan:
            ids = [plan["instance"]]
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) and item for item in ids):
        raise ValueError(f"Prior manifest must contain an instances list of assigned IDs: {path}")
    return {"name": path.name, "sha256": sha(body), "instances": sorted(set(ids))}


def select_cohort(rows, quotas, seed, exclusions):
    if not seed.strip():
        raise ValueError("The sampling seed cannot be blank")
    pools = defaultdict(list)
    known = set()
    for row in rows:
        instance = row["instance_id"]
        if instance in known:
            raise ValueError(f"Duplicate dataset instance {instance}")
        known.add(instance)
        pools[row["repo"]].append(instance)
    unrecognized = set(exclusions) - known
    if unrecognized:
        raise ValueError(f"Unknown Verified exclusions: {sorted(unrecognized)}")

    def rank(instance):
        # Delimit arbitrary UTF-8 seed text and the pinned dataset instance ID.
        return sha(json.dumps([seed, instance], ensure_ascii=False, separators=(",", ":")).encode())

    selected = []
    strata = {}
    for repo, quota in sorted(quotas.items()):
        pool = pools.get(repo, [])
        eligible = set(pool) - exclusions
        if quota > len(eligible):
            raise ValueError(f"{repo}: requested {quota}, eligible {len(eligible)} of {len(pool)}")
        ranked = sorted(eligible, key=lambda instance: (rank(instance), instance))
        chosen = ranked[:quota]
        selected.extend(chosen)
        strata[repo] = {"requested": quota, "population": len(pool), "eligible": len(eligible),
                        "selected": chosen}
    return {"instances": sorted(selected, key=lambda instance: (rank(instance), instance)),
            "strata": strata, "seed": seed, "algorithm": "sha256-json-seed-instance-v1"}


def sample_verified(cache, output, quota_specs, seed, priors, extra_ids):
    import pyarrow.parquet as pq

    quotas = quotas_by_repo(quota_specs)
    manifests = sorted((prior_instances(path) for path in priors), key=lambda row: (row["name"], row["sha256"]))
    with files("evalium.generation.prompts").joinpath("bug_patterns.toml").open("rb") as stream:
        pattern_sources = sorted({row["source"] for row in tomllib.load(stream)["patterns"]})
    exclusions = {"development_cases": available_cases(), "historical_pattern_sources": pattern_sources,
                  "additional_ids": sorted(set(extra_ids)), "prior_manifests": manifests}
    excluded = set(exclusions["development_cases"]) | set(pattern_sources) | set(extra_ids)
    for manifest in manifests:
        excluded.update(manifest["instances"])
    dataset = fetch(cache, "verified.parquet", DATASET_URL, VERIFIED_PARQUET_SHA256)
    columns = ["instance_id", "repo"]
    rows = pq.read_table(dataset, columns=columns).to_pylist()
    report = select_cohort(rows, quotas, seed, excluded)
    report.update(dataset_revision=DATASET_REVISION, dataset_sha256=VERIFIED_PARQUET_SHA256,
                  columns=columns, exclusions=exclusions)
    write_once(output, report)
    return report


def write_once(output, report):
    # Never overwrite a preregistration, including a concurrent one. Readers see complete files.
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.link(stream.name, output)
