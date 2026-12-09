import unittest
from sympy import Max, Min, oo


class EmptyExtrema(unittest.TestCase):
    def test_identities(self):
        try:
            low, high = Min(), Max()
        except ValueError as exc:
            self.fail(str(exc))
        self.assertEqual((low, high), (oo, -oo))
