import unittest

from sympy.combinatorics import Permutation


class SubclassConstructionTest(unittest.TestCase):
    def test_public_construction_retains_permutation_subclass(self):
        class Derived(Permutation):
            pass

        identity = Derived(2)
        enlarged = Derived(Derived([1, 0, 2]), size=4)
        with self.subTest(operation="identity"):
            self.assertIs(type(identity), Derived)
            self.assertEqual(identity.array_form, [0, 1, 2])
        with self.subTest(operation="resize"):
            self.assertIs(type(enlarged), Derived)
            self.assertEqual(enlarged.array_form, [1, 0, 2, 3])
