import unittest

from evalium.assertion_profile import assertion_profile


class AssertionProfileTests(unittest.TestCase):
    def test_scopes_to_one_callable_with_excerpt_relative_sites(self):
        profile = assertion_profile("""
            def test_request(self):
                def helper():
                    assert False
                with pytest.raises(ValueError):
                    request("bad")
                self.assertEqual(request("ok"), 7)
                assert request("ok") > 0
        """)
        self.assertEqual(profile["form_counts"], {"pytest.raises": 1, "self.assertEqual": 1, "assert_comparison": 1})
        self.assertEqual([s["line_in_excerpt"] for s in profile["recognized_sites"]], [5, 7, 8])

    def test_unrecognized_and_missing_evidence_are_distinct(self):
        self.assertEqual(assertion_profile("def test_x():\n    project_check(x)")["recognized_sites"], [])
        self.assertEqual(assertion_profile("def test_a(): pass\ndef test_b(): pass")["status"], "ambiguous_test_scope")
        self.assertEqual(assertion_profile("def test_:")["status"], "unparsed")
