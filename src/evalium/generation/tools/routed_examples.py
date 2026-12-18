"""Route one bounded evidence lookup to a pre-PR corpus using a local decision model."""

import json
import math
import os
from http.client import HTTPConnection, HTTPException
from time import monotonic
from typing import Annotated

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, StringConstraints

from ...models.auxiliary import decide
from ...observability import span
from .base_examples import BaseExamples, FindBaseExamples
from .feedback import Feedback

QUESTION = {
    "type": "choice",
    "instructions": "Which source should a regression test author search for the requested evidence?",
    "criteria": {
        "docs": "User-facing API contract, public usage examples or documented behavior",
        "tests": "Existing executable assertions, fixtures, test setup or regression cases",
    },
}
MIN_PROBABILITY = 0.75


class RouteEvidence(Action):
    intent: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=350)] = Field(
        description="Describe the evidence you need to write or justify your regression test."
    )
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)] = Field(
        description="Literal API name or phrase to search for in the base revision."
    )


def choose_corpus(model, action):
    payload = {"model": model, "state": {"intent": action.intent, "literal": action.query},
               "questions": {"source": QUESTION}}
    if model.startswith("hormouz/"):
        data = decide(payload["state"], payload["questions"], model.removeprefix("hormouz/"))
    else:
        data = local_decision(payload)
        if data["model"] != model:
            raise ValueError("Unexpected decision model")
    answer = data["answers"]["source"]
    probabilities = answer["probabilities"]
    if answer["type"] != "choice" or set(probabilities) != set(QUESTION["criteria"]):
        raise ValueError("Unexpected decision schema")
    if not all(type(p) in (float, int) and 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("Invalid probabilities")
    if not math.isclose(sum(probabilities.values()), 1, abs_tol=0.001):
        raise ValueError("Unnormalized probabilities")
    choice = answer["choice"]
    if probabilities[choice] != max(probabilities.values()):
        raise ValueError("Choice disagrees with probabilities")
    return {
        "choice": choice, "probabilities": probabilities,
        "status": "routed" if probabilities[choice] >= MIN_PROBABILITY else "abstained",
        "usage": data.get("usage"),
    }


def local_decision(payload):
    connection = HTTPConnection("127.0.0.1", int(os.environ.get("EVALIUM_DECISION_PORT", "11436")), timeout=3)
    try:
        connection.request("POST", "/v1/systemone", json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Decision service returned {response.status}")
        data = json.loads(response.read(16385))
        return data
    finally:
        connection.close()


class RoutedExamples(ToolExecutor):
    def __init__(self, base, model):
        self.search = BaseExamples(base)
        self.model = model

    def __call__(self, action: RouteEvidence, conversation=None):
        start = monotonic()
        with span("tool.route_evidence", model=self.model) as fields:
            try:
                decision = choose_corpus(self.model, action)
            except (OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
                decision = {"status": "unavailable", "error": type(exc).__name__}
            decision.update(model=self.model, elapsed_ms=round(1000 * (monotonic() - start), 2))
            fields.update(outcome=decision["status"], elapsed_ms=decision["elapsed_ms"])
            result = {"revision": "base", "matches": []}
            if decision["status"] == "routed":
                result = json.loads(self.search(FindBaseExamples(query=action.query, corpus=decision["choice"])).payload)
            return Feedback(payload=json.dumps({**result, "decision": decision}, ensure_ascii=False))


class RouteEvidenceTool(ToolDefinition[RouteEvidence, Feedback]):
    @classmethod
    def create(cls, conv_state, base, model):
        return [cls(description="Search for a literal in pre-PR evidence. Describe what you need and a configured "
                                "decision model chooses old tests or docs. On abstention, error or unhelpful "
                                "matches, choose the corpus yourself with find_base_examples.",
                    action_type=RouteEvidence, observation_type=Feedback, executor=RoutedExamples(base, model))]
