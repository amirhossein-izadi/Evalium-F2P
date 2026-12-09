import unittest

from requests import Request


class BinaryPreparationContract(unittest.TestCase):
    def test_opaque_body_and_encoded_query(self):
        try:
            body = Request("PUT", "http://example.org/", data=b"\xff").prepare()
            query = Request("GET", "http://example.org/", params=b"q=one").prepare()
        except (UnicodeDecodeError, TypeError) as exc:
            self.fail("Preparing supported bytes must succeed: " + type(exc).__name__)
        self.assertEqual(body.body, b"\xff")
        self.assertEqual(query.url, "http://example.org/?q=one")
