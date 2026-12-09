import unittest
from sympy import Symbol, srepr

class PublicRepresentation(unittest.TestCase):
    def test_recursive_container_representation(self):
        x, y = Symbol("x"), Symbol("y")
        self.assertEqual(srepr({x: y}), "{Symbol('x'): Symbol('y')}")
        self.assertEqual(srepr({x}), "{Symbol('x')}")
