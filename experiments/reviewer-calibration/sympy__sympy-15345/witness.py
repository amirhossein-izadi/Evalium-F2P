from sympy import Max, Min, Symbol
from sympy.printing.mathematica import mathematica_code
import unittest


class PrinterContract(unittest.TestCase):
    def test_extrema(self):
        x = Symbol("x")
        for operation in (Max, Min):
            printed = mathematica_code(operation(x, 2))
            self.assertTrue(printed.startswith(operation.__name__ + "[") and printed.endswith("]"), printed)
