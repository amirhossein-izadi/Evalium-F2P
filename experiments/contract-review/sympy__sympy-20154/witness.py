import unittest

from sympy.utilities.iterables import partitions


class PartitionSnapshots(unittest.TestCase):
    def test_partitions_retain_each_yielded_value(self):
        expected = {((3, 1),), ((1, 1), (2, 1)), ((1, 3),)}
        for with_size in (False, True):
            results = list(partitions(3, size=with_size))
            mappings = [entry[1] if with_size else entry for entry in results]
            self.assertEqual({tuple(sorted(mapping.items())) for mapping in mappings}, expected)
