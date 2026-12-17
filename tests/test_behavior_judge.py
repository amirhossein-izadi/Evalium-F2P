import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from litellm import ModelResponse
from pydantic import SecretStr

from evalium.agent import generate_pair
from evalium.generation.behavior_judge import feedback, parse_gap
from evalium.provider import Provider


class BehaviorJudgeTests(unittest.TestCase):
    issue = "Left and right sides must retain their units."
    review: ClassVar[dict] = {
        "evidence_line": 1,
        "input": "right side",
        "expected": "unchanged units",
        "why_missed": "only the left side is asserted",
    }

    def test_sdk_can_report_skipped_sibling_after_terminal_test_submission(self):
        from evalium.generation.tools.feedback import Feedback
        error = Feedback.from_text("Sibling tool call skipped", is_error=True)
        self.assertIn("Sibling tool call skipped", [part.text for part in error.to_llm_content])
        self.assertTrue(error.is_error)

    def test_ungrounded_and_malformed_reviews_abstain(self):
        for text in [
            "42",
            "{}",
            "not json",
            json.dumps({"gap": {**self.review, "evidence_line": 444}}),
            json.dumps({"gap": {**self.review, "unexpected": "extra"}}),
            '{"gap":null}',
        ]:
            self.assertEqual(feedback(parse_gap(text, [self.issue])), "")
        self.assertIn(
            "only the left",
            feedback(parse_gap(json.dumps({"gap": self.review}), [self.issue])),
        )

    def test_same_model_budget_and_visibility_through_two_live_sdk_forks(self):
        requests = []
        n = 0

        def answer(**kwargs):
            nonlocal n
            n += 1
            requests.append(kwargs)
            if n == 3:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "review",
                            "type": "function",
                            "function": {
                                "name": "record_review",
                                "arguments": json.dumps({"gap": self.review}),
                            },
                        }
                    ],
                }
                reason = "tool_calls"
            else:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"tool-{n}",
                            "type": "function",
                            "function": {
                                "name": "submit_test",
                                "arguments": json.dumps(
                                    {
                                        "source": f"# attempt {n}",
                                        "behavior": "Check the public units",
                                    }
                                ),
                            },
                        }
                    ],
                }
                reason = "tool_calls"
            return ModelResponse(
                id=f"reply-{n}",
                choices=[{"message": message, "finish_reason": reason}],
                usage={"prompt_tokens": 100, "completion_tokens": 12},
            )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sandbox = SimpleNamespace(
                case=SimpleNamespace(
                    head=root,
                    base=root,
                    instance=SimpleNamespace(issue=self.issue, context=[]),
                    patch="production change",
                ),
                verify=lambda source, repeats: {
                    "behavioral_candidate": False,
                    "observations": [
                        {"revision": "base", "status": "passed"},
                        {"revision": "head", "status": "passed"},
                    ],
                },
            )
            provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=answer):
                generate_pair(
                    sandbox,
                    provider,
                    root,
                    arms=("guided", "judge"),
                    dispatch_limit=3,
                    direct_draft=True,
                    no_provider_reasoning=True,
                )
            self.assertTrue(
                all(
                    req["extra_body"]["reasoning"] == {"effort": "none"}
                    for req in requests
                )
            )
            self.assertEqual(len(requests), 4)
            self.assertEqual(
                [t["function"]["name"] for t in requests[0]["tools"]], ["submit_test"]
            )
            self.assertIn(
                "find_base_examples",
                [t["function"]["name"] for t in requests[1]["tools"]],
            )
            self.assertEqual(
                [t["function"]["name"] for t in requests[2]["tools"]], ["record_review"]
            )
            self.assertNotIn("why_missed", str(requests[1]["messages"]))
            self.assertIn("only the left side", str(requests[3]["messages"]))
            for arm, count in [("guided", 1), ("judge", 2)]:
                usage = json.loads((root / arm / "usage.json").read_bytes())
                self.assertEqual(usage["dispatch_limit"], 3)
                self.assertEqual(usage["dispatch_count"], count)
                self.assertTrue(usage["usage_complete"])
            self.assertEqual(
                json.loads((root / "judge/behavior-review.json").read_bytes())[
                    "status"
                ],
                "gap",
            )
