"""Ground a proposed behavioral assertion in the issue and the actual draft."""

import ast
import re
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from pydantic import BaseModel, ConfigDict, Field

from .behavior_judge import parse_gap
from ..tools.feedback import Feedback


class ContractGap(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    change: Literal["add_case", "relax_oracle"]
    evidence_line: int = Field(ge=1, strict=True)
    draft_line: int = Field(ge=1, strict=True)
    input: str = Field(min_length=3, max_length=450)
    allowed_variation: str = Field(min_length=4, max_length=450)
    predicate: str = Field(min_length=3, max_length=650, description="Python boolean expression using actual")
    oracle: Literal["semantic", "specified_text"]


class ContractAction(Action):
    gap: ContractGap | None


class RecordContractTool(ToolDefinition[ContractAction, Feedback]):
    @classmethod
    def create(cls, conv_state=None):
        return [cls(description="Record one grounded assertion change, or abstain.",
                    action_type=ContractAction, observation_type=Feedback)]


def parse_contract(arguments, issue_lines, source, schema=ContractGap):
    review = parse_gap(arguments, issue_lines, schema)
    if review["status"] != "gap":
        return review
    lines = source.splitlines()
    index = review["draft_line"] - 1
    if index >= len(lines) or not lines[index].strip():
        return {"status": "unsupported_draft"}
    review.update(issue_quote=review["evidence"], draft_quote=lines[index].strip())
    try:
        expression = ast.parse(review["predicate"], mode="eval")
    except (SyntaxError, ValueError):
        return {"status": "invalid_predicate"}
    if not any(isinstance(node, ast.Name) and node.id == "actual" for node in ast.walk(expression)):
        return {"status": "missing_observable"}
    # Reject direct literal equality accidentally reintroduced in a semantic proposal.
    # The writer still checks the meaning of expressions and can decline a suggestion.
    for node in ast.walk(expression):
        if not isinstance(node, ast.Compare):
            continue
        for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators):
            if not isinstance(op, (ast.Eq, ast.NotEq)):
                continue
            for operand in (left, right):
                if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                    if review["oracle"] != "specified_text" or operand.value not in review["issue_quote"]:
                        return {"status": "unsupported_exact_text"}
    return review


def draft_signals(patch, source):
    """Surface sibling comparison families in changed dispatch tables and literal oracles."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    families = {"ordering": {"Lt", "LtE", "Gt", "GtE"}, "equality": {"Eq", "NotEq"},
                "membership": {"In", "NotIn"}, "identity": {"Is", "IsNot"}}
    added = "\n".join(line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
    patched = set(re.findall(r"\bast\.(\w+)\b", added))
    exercised = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for arg in node.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                continue
            try:
                parsed = ast.parse(arg.value, mode="eval").body
            except (SyntaxError, ValueError):
                continue
            if isinstance(parsed, ast.Compare):
                exercised.update(type(op).__name__ for op in parsed.ops)
    missing = {name: sorted(members & patched) for name, members in families.items()
               if members & patched and not members & exercised}
    literals = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "assertEqual" and len(node.args) >= 2
                and any(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args[:2])):
            snippet = ast.get_source_segment(source, node)
            if snippet:
                literals.append(snippet[:300])
    return {"patch_operator_families_absent_from_literal_draft_inputs": missing,
            "draft_literal_equalities_to_check_against_issue": literals[:4]}


def historical_challenges(instance_id, issue, patch):
    from importlib.resources import files
    import tomllib

    catalog = files("evalium.generation.prompts").joinpath("bug_patterns.toml")
    changes = "\n".join(line[1:] for line in patch.splitlines()
                        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
    return [item["challenge"] for item in tomllib.loads(catalog.read_text())["patterns"]
            if item["source"] != instance_id and re.search(item["issue"], issue)
            and re.search(item["diff"], changes)][:2]
