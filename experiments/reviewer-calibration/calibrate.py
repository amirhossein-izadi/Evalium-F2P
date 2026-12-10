"""A development-only challenge with two missing assertions and a complete negative."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from evalium.agent import generate_pair, select_candidate
from evalium.case import sha
from evalium.discrimination.outcomes import outcome
from evalium.generation.tools.submission import SubmitTest
from evalium.provider import Provider
from evalium.results import write_json
from evalium.sandbox import Sandbox
from evalium.verified import load_public, prepare_verified

INSTANCE = "sympy__sympy-15809"
CHECKS = {"Min": "oo", "Max": "-oo"}
HEADER = """import unittest
from sympy import Max, Min, oo


class EmptyExtrema(unittest.TestCase):
    def test_identities(self):
"""


@contextmanager
def wrong_value(sandbox, missing):
    with TemporaryDirectory() as directory:
        root = Path(directory) / "variant"
        shutil.copytree(sandbox.case.head, root)
        path = root / "sympy/functions/elementary/miscellaneous.py"
        original = path.read_text()
        prefix, method = original.split("class MinMaxBase(Expr, LatticeOp):", 1)
        anchor = "    def __new__(cls, *args, **assumptions):\n"
        assert method.startswith("\n" + anchor)
        code = f"        if not args and cls is {missing}:\n            return S.Zero\n"
        path.write_text(prefix + "class MinMaxBase(Expr, LatticeOp):" + method.replace(anchor, anchor + code, 1))
        worker = Sandbox(replace(sandbox.case, head=root), sandbox.image, platform=sandbox.platform,
                         python=sandbox.python, native_panel=sandbox.native_panel)
        worker.changed = {}
        yield worker


def run_case(root, missing, shared, provider):
    stage = root / (missing or "complete")
    stage.mkdir()
    draft = HEADER + "".join(f"        self.assertEqual({name}(), {value})\n"
                             for name, value in CHECKS.items() if name != missing)
    seed = SubmitTest(source=draft, behavior="Check the specified empty extrema identities.")
    arms = ("guided", "judge")
    attempts = generate_pair(shared, provider, stage, arms=arms, calibration_draft=seed,
                             dispatch_limit=6, draft_dispatch_limit=6)
    review = json.loads((stage / "judge/behavior-review.json").read_text())
    # Check the suggested input and expected sign. The issue and actual test execution
    # provide independent evidence; free-text explanation is retained for inspection.
    expectation = review.get("expected", "")
    negative = bool(re.search(r"-\s*(?:oo|inf|∞)|negative\s*inf|minus\s*inf|NegativeInfinity", expectation, re.I))
    infinity = bool(re.search(r"\boo\b|Infinity|infinite|∞", expectation, re.I))
    grounded = (review["status"] == "gap" and bool(missing)
                and missing.lower() in (review["input"] + expectation).lower()
                and missing.lower() in review["evidence"].lower()
                and infinity and negative == (missing == "Max"))
    result = {"missing": missing, "review": review, "correct_suggestion": grounded, "arms": {}}
    for arm in arms:
        selected, reason = select_candidate(attempts[arm], prefer_revision_on_tie=True)
        source = (stage / arm / selected["artifact"]).read_bytes()
        ref = shared.verify(source, repeats=3)
        result["arms"][arm] = {"source": source.decode(), "selected_sha256": sha(source),
                               "f2p": ref["behavioral_candidate"], "selection": reason}
    if missing:
        with wrong_value(shared, missing) as worker:
            for label, code in [("draft", draft), *((a, result["arms"][a]["source"]) for a in arms)]:
                obs = [worker.observe("head", code.encode()) for _ in range(3)]
                write_json(stage / (label + "-wrong-value.json"), obs)
                verdict = outcome(obs, obs[0].get("test"))
                if label == "draft":
                    result["draft_outcome"] = verdict
                else:
                    result["arms"][label]["wrong_value_outcome"] = verdict
        result["converted"] = bool(grounded and result["draft_outcome"] == "accepted"
                                   and result["arms"]["judge"]["f2p"]
                                   and result["arms"]["judge"]["wrong_value_outcome"] == "rejected")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    provider = Provider.load("opencode-go/deepseek-v4.1-flash", None)
    if (provider.input_cap, provider.output_cap) != (32768, 1800):
        raise ValueError("Calibration requires the registered 32768/1800 caps")
    row, = load_public(args.cache, [INSTANCE])
    args.output.mkdir(parents=True, exist_ok=False)
    with prepare_verified(args.cache, row, policy="cached") as (_, sandbox, _):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(run_case, args.output, missing, sandbox, provider) for missing in ("Min", "Max", None)]
            cases = [f.result() for f in futures]
        write_json(args.output / "calibration.json", {"instance": INSTANCE, "model": provider.model,
                   "settings": provider.runtime_settings(), "dispatch_cap_per_arm": 6, "image": sandbox.image, "cases": cases})


if __name__ == "__main__":
    main()
