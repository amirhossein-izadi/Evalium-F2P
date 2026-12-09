import unittest
from sympy import Max, pycode, symbols

class PrinterArity(unittest.TestCase):
    def test_third_operand_is_printed(self):
        a, b, c = symbols("a b c")
        self.assertEqual(pycode(Max(a, b, c)), "max(a, b, c)")
