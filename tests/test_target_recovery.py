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
