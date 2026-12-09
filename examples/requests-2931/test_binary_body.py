import unittest

from requests import Request


class BinaryBodyTest(unittest.TestCase):
    def test_put_preserves_non_ascii_bytes(self):
        body = bytes([0xC3, 0xB6, 0x00, 0xFF])
        request = Request("PUT", "http://example.org/", data=body).prepare()
        self.assertEqual(request.body, body)
