from sympy import Lt, Eq
from sympy.parsing.sympy_parser import parse_expr
import unittest


class ParseContract(unittest.TestCase):
    def test_preserves_relation(self):
        for expression, op in (("1 < 2", Lt), ("1 == 2", Eq)):
            self.assertEqual(parse_expr(expression, evaluate=False), op(1, 2, evaluate=False))
