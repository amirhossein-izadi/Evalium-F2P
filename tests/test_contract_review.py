import json
import unittest

from evalium.generation.behavior_judge import feedback
from evalium.generation.contract_review import parse_contract


class ContractReviewTests(unittest.TestCase):
    issue = ["Keep relational expressions unevaluated."]
    draft = "self.assertEqual(parse('<'), expected_lt)"

    def parse(self, **updates):
        gap = {
            "change": "add_case", "evidence_line": 1, "issue_quote": "relational expressions",
            "draft_quote": self.draft, "input": "parse equality", "expected": "unevaluated equality",
            "why_missed": "Only less-than is asserted", "allowed_variation": "different printed form",
            "predicate": "actual == unevaluated_eq", "oracle": "semantic",
            **updates,
        }
        return parse_contract(json.dumps({"gap": gap}), self.issue, self.draft)

    def test_family_member_can_be_suggested_and_sent_to_writer(self):
        proposal = self.parse()
        self.assertEqual(proposal["status"], "gap")
        self.assertIn("actual == unevaluated_eq", feedback(proposal))

    def test_speculative_quotes_or_unobserved_predicates_stay_out_of_feedback(self):
        for fields in ({"issue_quote": "display order"}, {"draft_quote": "print(x)"},
                       {"predicate": "True"}, {"predicate": "actual = 5"},
                       {"predicate": "str(actual) == 'expected text'"},
                       {"predicate": "actual == 'other'", "oracle": "specified_text"}):
            with self.subTest(fields=fields):
                self.assertEqual(feedback(self.parse(**fields)), "")

    def test_replacement_preserves_freedom_to_reorder_unordered_output(self):
        review = self.parse(change="relax_oracle", predicate="set(actual) == expected_members",
                            allowed_variation="any enumeration of the same members")
        self.assertIn("relax_oracle", feedback(review))
        self.assertIn("any enumeration", feedback(review))

    def test_explicit_literal_allowed_for_exact_text(self):
        review = self.parse(predicate="actual == 'relational expressions'", oracle="specified_text")
        self.assertEqual(review["status"], "gap")
