import unittest

from sympy import itermonomials, symbols


class MixedMonomials(unittest.TestCase):
    def test_total_degree_in_both_intervals(self):
        x, y = symbols("x y")
        for upper in (3, 4):
            terms = set(itermonomials([x, y], upper, 3))
            self.assertIn(x*x*y, terms)
            self.assertNotIn(x*y, terms)
