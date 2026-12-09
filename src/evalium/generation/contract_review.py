"""Ground a proposed behavioral assertion in the issue and the actual draft."""

import ast
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from pydantic import Field

from .behavior_judge import Gap, parse_gap
from .tools.feedback import Feedback


class ContractGap(Gap):
    change: Literal["add_case", "relax_oracle"]
    issue_quote: str = Field(min_length=3, max_length=400)
    draft_quote: str = Field(min_length=3, max_length=500)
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


def parse_contract(arguments, issue_lines, source):
    review = parse_gap(arguments, issue_lines, ContractGap)
    if review["status"] != "gap":
        return review
    if review["issue_quote"] not in review["evidence"]:
        return {"status": "unsupported_quote"}
    if not any(review["draft_quote"] in line for line in source.splitlines()):
        return {"status": "unsupported_draft"}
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
