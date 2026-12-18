"""Aggregate actual provider usage without charging inherited prefixes twice."""
import json
from collections import Counter

from ..cache import digest
from ..generation.pipeline.accounting import charges
from ..orchestration.cohort import delivered
from .population import token_buckets


def _cost(usage, counts, physical, *, discount=True):
    prices = usage["catalog_pricing"]
    cached = counts["cache_read_tokens"] if discount else 0
    written = counts["cache_write_tokens"] if discount else 0
    rates = {"prompt": counts["prompt_tokens"] - cached - written, "completion": counts["completion_tokens"],
             "input_cache_read": cached, "input_cache_write": written}
    if prices.get("unit") != "token" or any(prices.get(k) is None for k, n in rates.items() if n):
        return None
    return sum(float(prices[k]) * n for k, n in rates.items() if n) + physical * float(prices.get("request") or 0)


def _branch(folder, entry, prices):
    totals = Counter()
    tokens_complete = cache_complete = reads_complete = True
    undiscounted = 0.0
    estimate = 0.0
    for stage, record in entry.get("stages", {}).items():
        path = folder / stage / "usage.json"
        usage = json.loads(path.read_bytes())
        inherited = usage.get("inherited_dispatches", 0)
        charge = charges(usage, inherited)
        if (usage["catalog_pricing"] != prices or record["evidence"]["usage.json"] != digest(path)
                or any(record[k] != value for k, value in charge.items())):
            raise ValueError(f"Unverified matrix usage in {folder.name}/{stage}")
        totals.update({"logical_dispatches": charge["logical"], "physical_dispatches": charge["physical"]})
        if not charge["physical"]:
            continue
        counts = charge["physical_tokens"]
        if counts is None:
            tokens_complete = False
            continue
        totals.update(counts)
        # Some providers report reads but omit writes. Keep the known bucket
        # without treating an absent write counter as a measured zero.
        profile = usage["usage_profile"]
        if profile["cache_read_measured_calls"] != usage["dispatch_count"]:
            reads_complete = False
        if undiscounted is not None:
            amount = _cost(usage, counts, charge["physical"], discount=False)
            undiscounted = None if amount is None else undiscounted + amount
        if token_buckets(usage) is None:
            cache_complete = False
        elif estimate is not None:
            amount = _cost(usage, counts, charge["physical"])
            estimate = None if amount is None else estimate + amount
    if entry["status"] == "blocked_by_prefix":
        totals["logical_dispatches"] = entry["inherited"]
    measured = tokens_complete and cache_complete
    return {"status": entry["status"], "logical_dispatches": totals["logical_dispatches"],
            "physical_dispatches": totals["physical_dispatches"],
            "prompt_tokens": totals["prompt_tokens"] if tokens_complete else None,
            "completion_tokens": totals["completion_tokens"] if tokens_complete else None,
            "cache_read_tokens": totals["cache_read_tokens"] if tokens_complete and reads_complete else None,
            "estimated_cost_usd_without_cache_discount": undiscounted if tokens_complete else None,
            "cache_write_tokens": totals["cache_write_tokens"] if measured else None,
            "uncached_input_tokens": (totals["prompt_tokens"] - totals["cache_read_tokens"]
                                      - totals["cache_write_tokens"]) if measured else None,
            "estimated_cost_usd": estimate if measured else None}


def _usage(case, record, cohort):
    pair = json.loads((case / "pair.json").read_bytes())
    path = case / "comparison.json"
    manifest = case / "comparison-manifest.json"
    receipt = json.loads(path.read_bytes())
    declaration = json.loads(manifest.read_bytes())
    variants = cohort["matrix"]["matrix"]["variants"]
    order = [v["label"] for v in variants]
    if cohort["matrix"]["counterbalance"] and cohort["instances"].index(case.name) % 2:
        order.reverse()
    bindings = {m["label"]: {"model": m["model"], "runtime": cohort["model_settings"][m["label"]]["runtime"]}
                for m in cohort["matrix"]["models"]}
    if (declaration["order"] != order or list(receipt["branches"]) != order
            or declaration["providers"] != bindings
            or pair["runs"] != record["runs"] or pair["instance"] != case.name
            or pair["comparison_sha256"] != digest(path) or receipt["manifest_sha256"] != digest(manifest)
            or declaration["instance"] != case.name or declaration["study"] != cohort["matrix"]["matrix"]
            or receipt["implementation"] != {k: v for k, v in cohort["matrix_implementation"].items()
                                              if k != "experiment/matrix.py"}):
        raise ValueError(f"Inconsistent matrix checkpoint for {case.name}")
    branches = {}
    for variant in variants:
        label = variant["label"]
        entry = receipt["branches"][label]
        expected = {"draft", *variant["arms"]} if entry["status"] in {"generated", "interrupted"} else (
            set() if entry["status"] == "blocked_by_prefix" else {"draft"})
        if set(entry.get("stages", {})) != expected:
            raise ValueError("Invalid recorded matrix stages")
        prices = cohort["model_settings"][variant["provider"]]["pricing"]
        branches[label] = _branch(case / "variants" / label, entry, prices)
    for key in ("physical_dispatches", "logical_dispatches"):
        if sum(b[key] for b in branches.values()) != receipt[key]:
            raise ValueError("Unreconciled dispatch totals")
    return branches


def summarize_matrix(root, cohort):
    ids, arms = cohort["instances"], cohort["arms"]
    from ..config.matrix import WriterMatrix

    study = WriterMatrix.model_validate(cohort["matrix"]["matrix"])
    if (not ids or len(ids) != len(set(ids)) or ids != cohort["matrix"]["instances"]
            or any(not name or name.startswith(".") or (root / name).name != name for name in ids)
            or arms != [f"{v.label}/{arm}" for v in study.variants for arm in v.arms]):
        raise ValueError("Invalid matrix cohort manifest")
    rows, totals, gaps = [], Counter(), set()
    solved = dict.fromkeys(arms, 0)
    for instance in ids:
        case = root / instance
        path = case / "result.json"
        result = json.loads(path.read_bytes()) if path.exists() else {}
        if result and (result["instance"] != instance or result["dataset_revision"] != cohort["dataset_revision"]):
            raise ValueError("Mismatched cohort result")
        status = result.get("status", "not_started")
        if status == "ready" and result.get("phase") != "complete":
            status = "in_progress"
        record = {"instance": instance, "status": status,
                  "seconds": result.get("seconds"), "delivered": {}, "usage": {}}
        if result.get("phase") == "complete":
            if ([r["arm"] for r in result["runs"]] != arms
                    or any(r.get("instance", instance) != instance for r in result["runs"])):
                raise ValueError("Mismatched matrix arms")
            record["usage"] = _usage(case, result, cohort)
            for run in result["runs"]:
                record["delivered"][run["arm"]] = delivered(run)
                solved[run["arm"]] += int(delivered(run))
            for usage in record["usage"].values():
                for key, value in usage.items():
                    if value is None:
                        gaps.add(key)
                    elif key != "status":
                        totals[key] += value
        elif result.get("model_dispatch") == "started":
            record["usage_unknown"] = True
        rows.append(record)
    return {"assigned": len(ids), "delivered_by_arm": solved, "instances": rows,
            "usage_gaps": [r["instance"] for r in rows if r.get("usage_unknown")],
            "completed_usage": {k: None if k in gaps else totals[k] for k in sorted(set(totals) | gaps)}}
