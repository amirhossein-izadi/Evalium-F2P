import unittest
from sympy import Symbol, lambdify


class SingletonResults(unittest.TestCase):
    def test_runtime_type(self):
        x = Symbol("x")
        self.assertEqual(lambdify([], (1,), "math")(), (1,))
        self.assertEqual(lambdify(x, (x,), "math")(3), (3,))
        self.assertEqual(lambdify(x, (x, 2), "math")(3), (3, 2))
