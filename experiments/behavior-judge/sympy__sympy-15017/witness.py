import unittest

from sympy import Array


class ArrayCardinality(unittest.TestCase):
    def test_scalar_zero_and_empty_axis(self):
        self.assertEqual(len(Array(0)), 1)
        self.assertEqual(len(Array([], (0,))), 0)
