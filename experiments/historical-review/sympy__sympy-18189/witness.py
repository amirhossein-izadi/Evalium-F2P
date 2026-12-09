import unittest
from sympy import symbols, diophantine


class ReorderedSolutions(unittest.TestCase):
    def test_signed_permutations(self):
        m, n = symbols('m n', integer=True)
        actual = diophantine(m**4 + n**4 - 97, syms=(n, m), permute=True)
        self.assertEqual(actual, {(i*a, j*b) for a, b in ((2, 3), (3, 2))
                                  for i in (-1, 1) for j in (-1, 1)})
