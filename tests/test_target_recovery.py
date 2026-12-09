import unittest

from evalium.generation.selection import target_recovery


class RecoveryTests(unittest.TestCase):
    @staticmethod
    def attempt(line_hits, arcs):
        observations = []
        for hits in line_hits:
            observations.append({"revision": "head", "status": "passed", "test": "case",
                                 "test_body_changed_lines": {"calc.py": {"eligible": [1, 2, 3], "hit": hits}},
                                 "test_body_changed_branches": {"calc.py": {"eligible": [[2, 3], [2, 9]], "hit": arcs}}})
        return {"observations": observations, "behavioral_candidate": True}

    def test_blind_baseline_scored_on_same_targets_as_guided(self):
        draft = self.attempt([[1]], [[2, 3]])
        final = self.attempt([[1, 2, 3], [1, 2]], [[2, 3], [2, 9]])
        blind = target_recovery(draft, final, {})
        hints = [dict(file="calc.py", line=2), dict(file="calc.py", line=3)]
        informed = target_recovery(draft, final, {"uncovered_changed_lines_shown": hints})
        self.assertEqual(blind["lines"], {"targets": hints, "scope": "test_body_changed_lines", "shown": [], "status": "measured", "reached": hints[:1]})
        self.assertEqual(informed["lines"]["shown"], hints)
        self.assertEqual(informed["lines"]["reached"], blind["lines"]["reached"])
        self.assertEqual(blind["branches"]["reached"], [{"file": "calc.py", "from": 2, "to": 9}])
        final["observations"] = []
        self.assertIsNone(target_recovery(draft, final, {})["lines"]["reached"])

    def test_preflight_prioritizes_shared_gaps_for_every_arm(self):
        from evalium.generation.selection import coverage_targets

        draft = self.attempt([[]], [])
        panel = self.attempt([[1, 2]], [[2, 3]])["observations"][0]
        targets = coverage_targets(draft, panel)
        self.assertEqual([item["line"] for item in targets["lines"]["targets"]], [3, 1, 2])
        self.assertEqual(targets["branches"]["targets"][0], {"file": "calc.py", "from": 2, "to": 9})
        self.assertEqual(targets["lines"]["also_missed_by_control"], [{"file": "calc.py", "line": 3}])
        final = self.attempt([[3]], [])
        record = target_recovery(draft, final, {"common_coverage_targets": targets})
        self.assertEqual(record["lines"]["shown"], [])
        self.assertEqual(record["lines"]["targets"], targets["lines"]["targets"])
        self.assertEqual(record["lines"]["reached"], targets["lines"]["also_missed_by_control"])

    def test_control_with_incompatible_or_missing_body_coverage_cannot_rank_targets(self):
        from evalium.generation.selection import coverage_targets

        draft = self.attempt([[]], [])
        control = self.attempt([[1]], [])["observations"][0]
        for override in ({"revision": "base"}, {"status": "timeout"}, {"test_body_coverage_measured": False},
                         {"test_body_changed_lines": {"other.py": {"eligible": [1, 2, 3], "hit": []}}}):
            row = coverage_targets(draft, {**control, **override})["lines"]
            self.assertEqual(row["basis"], "draft_only")
            self.assertIsNone(row["also_missed_by_control"])
            self.assertEqual([item["line"] for item in row["targets"]], [1, 2, 3])
