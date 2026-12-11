from inspect import Parameter
import unittest

from sphinx.util.inspect import signature_from_str


class PositionalDefaultTest(unittest.TestCase):
    def test_parsed_signature_keeps_positional_only_default(self):
        params = signature_from_str("(required, optional=0, /, regular=1)").parameters
        self.assertIs(params["required"].default, Parameter.empty)
        self.assertIs(params["optional"].kind, Parameter.POSITIONAL_ONLY)
        self.assertEqual(str(params["optional"].default), "0")
        self.assertEqual(str(params["regular"].default), "1")
