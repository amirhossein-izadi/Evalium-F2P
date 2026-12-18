"""Validate a contract suggestion against a public edit before showing it to the writer."""
import ast
import json
from difflib import unified_diff
from importlib.resources import files
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from ...artifacts import sha
from ...scoring.outcomes import outcome, witness_relation
from ..revision.behavior_judge import review_draft
from ..revision.contract_review import ContractGap
from .review_probes import observe_twice, variant_worker
from ..tools.feedback import Feedback


class TrainingGap(ContractGap):
    change: Literal["add_case"]
    edit: int = Field(ge=1, strict=True)
    region: Literal["changed", "preserved"]
    preserve: str = Field(min_length=3, max_length=450)
    non_assertion: str = Field(min_length=3, max_length=450)
    probe: str = Field(min_length=1, max_length=5000)


class ChallengeAction(Action):
    gap: TrainingGap | None


class CompactGap(TrainingGap):
    # There is no edit-type decision in this tool. Never coerce a contrary request.
    change: SkipJsonSchema[Literal["add_case"]] = "add_case"


class CompactAction(Action):
    gap: CompactGap | None


class RecordChallengeTool(ToolDefinition[ChallengeAction | CompactAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None, *, compact=False):
        return [cls(description="Test one issue-backed public contract or abstain.",
                    action_type=CompactAction if compact else ChallengeAction, observation_type=Feedback)]


def executable_predicate(probe, predicate):
    """The declared predicate must be the actual final assertion, never evaluated here."""
    try:
        compile(probe, "<probe>", "exec", dont_inherit=True)
        tree = ast.parse(probe)
        expected = ast.parse(predicate, mode="eval").body
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return False
    methods = [m for cls in tree.body if isinstance(cls, ast.ClassDef)
               for m in cls.body if isinstance(m, ast.FunctionDef) and m.name.startswith("test")]
    if len(methods) != 1:
        return False
    body = methods[0].body
    if not isinstance(body[-1], ast.Assert) or ast.dump(body[-1].test) != ast.dump(expected):
        return False
    if not any(isinstance(n, ast.Name) and n.id == "actual" for n in ast.walk(expected)):
        return False
    return any(_assigns_actual(statement) for statement in body[:-1])


def _assigns_actual(node):
    """Blocks such as with and try share method locals. Nested definitions do not."""
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return False
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "actual" for t in node.targets)
    if isinstance(node, ast.AnnAssign):
        return node.value is not None and isinstance(node.target, ast.Name) and node.target.id == "actual"
    return any(_assigns_actual(child) for child in ast.iter_child_nodes(node))


def probe_status(review, first):
    """Recompute the claim from public training observations, including stable identity."""
    proof = review["proof"]
    key = proof["rival_id"]
    if (first["outcomes"].get(key) != "accepted" or proof["draft_sha256"] != first["sha256"]
            or proof["probe_sha256"] != sha(review["probe"].encode())
            or not executable_predicate(review["probe"], review["predicate"])):
        return "invalid_probe"
    reference = proof["reference"]
    observations = reference["observations"]
    test = observations[0].get("test") if observations else None
    base, head = ([o for o in observations if o["revision"] == side] for side in ("base", "head"))
    if len(base) != 2 or len(head) != 2 or outcome(head, test) != "accepted":
        return "invalid_reference"
    if review["region"] == "changed":
        if not reference["behavioral_candidate"] or outcome(base, test) != "rejected":
            return "unsupported_change"
    elif review["region"] != "preserved" or outcome(base, test) != "accepted":
        return "unsupported_preservation"
    joint = proof.get("joint", {})
    if (joint.get("revision") != "head" or joint.get("status") != "passed"
            or joint.get("panel", {}).get("status") != "passed"):
        return "joint_failed"
    runs = proof.get("runs", [])
    if len(runs) != 2 or any(r.get("revision") != "head" for r in runs):
        return "missing_runs"
    relation = witness_relation(first["outcomes"][key], outcome(runs, test))
    if relation == "disputed":
        line, = [m.body[-1].lineno for cls in ast.parse(review["probe"]).body if isinstance(cls, ast.ClassDef)
                 for m in cls.body if isinstance(m, ast.FunctionDef) and m.name.startswith("test")]
        if any(r.get("test_line") != line for r in runs):
            return "different_assertion"
    return "confirmed" if relation == "disputed" else relation


def economical_review(llm, provider, training, draft):
    """Scope effort to a single request and keep explicit writer settings intact."""
    previous = llm.reasoning_effort
    if (provider.supports_low_effort and previous is None and not llm._no_provider_reasoning
            and provider.writer_thinking == "default"):
        llm.reasoning_effort = "low"
    try:
        slot = len(llm._dispatches)
        review = review_training(llm, training, draft, compact=True)
        return {**review, "review_mode": "compact", "effort": llm.reasoning_effort,
                "dispatch_index": slot}
    finally:
        llm.reasoning_effort = previous


def review_training(llm, hardening, draft, *, compact=False):
    box = hardening.sandbox
    first = hardening.rows[0]
    edits = []
    for key, rival in hardening.rivals.items():
        if first["outcomes"].get(key) != "accepted":
            continue
        original = (box.case.head / rival.path).read_text()
        diff = "".join(unified_diff(original.splitlines(True), rival.content.decode().splitlines(True), n=1))
        item = {"edit": len(edits) + 1, **rival.describe()}
        if len(diff) <= 2400:
            item["difference_from_fixed"] = diff
        else:
            item["diff_omitted_chars"] = len(diff)
        edits.append(item)
    review = review_draft(llm, box.case.instance.issue, box.case.patch, draft.source.decode(),
                          contract=True, rivals=edits, compact=compact)
    review["survivors"] = [e["id"] for e in edits]
    if review["status"] != "gap":
        return review
    if review["edit"] > len(edits) or not executable_predicate(review["probe"], review["predicate"]):
        return {**review, "status": "invalid_probe"}
    key = edits[review["edit"] - 1]["id"]
    probe = review["probe"].encode()
    reference = box.verify(probe, repeats=2)
    proof = {"draft_sha256": first["sha256"], "probe_sha256": sha(probe),
             "rival_id": key, "reference": reference}
    review["proof"] = proof
    if probe_status(review, first) == "joint_failed":
        proof["joint"] = box.observe("head", probe, "combined")
    if probe_status(review, first) == "missing_runs":
        with variant_worker(box, hardening.rivals[key]) as worker:
            proof["runs"] = observe_twice(worker, probe, reference["observations"][0]["test"])["runs"]
    review["status"] = probe_status(review, first)
    return review


def verified_feedback(review):
    if review["status"] != "confirmed":
        return ""
    fields = ("region", "issue_quote", "draft_quote", "input", "predicate", "preserve",
              "allowed_variation", "non_assertion", "probe")
    guidance = files("evalium.generation.prompts").joinpath("verified_gap.md").read_text()
    return "\n" + guidance + json.dumps({k: review[k] for k in fields}, ensure_ascii=False)
