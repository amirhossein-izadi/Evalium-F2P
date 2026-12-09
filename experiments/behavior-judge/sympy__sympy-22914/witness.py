import unittest
from sympy import Max, Min, pycode, symbols

class PythonPrinterContract(unittest.TestCase):
    def test_extrema_use_python_builtins(self):
        a, b = symbols("a b")
        self.assertEqual(pycode(Min(a, b)), "min(a, b)")
        self.assertEqual(pycode(Max(a, b)), "max(a, b)")
