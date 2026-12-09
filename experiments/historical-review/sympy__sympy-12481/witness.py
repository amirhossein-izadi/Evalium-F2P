import unittest
from sympy.combinatorics import Permutation


class CycleComposition(unittest.TestCase):
    def test_composition(self):
        self.assertEqual(Permutation([[0, 1], [0, 1]]).array_form, [0, 1])
        self.assertEqual(Permutation([[0, 1], [1, 2]]).array_form, [2, 0, 1])
