import unittest

from requests import Request


class PreparedRequestTest(unittest.TestCase):
    def test_bodyless_get_omits_content_length(self):
        request = Request("GET", "http://example.org/").prepare()
        self.assertNotIn("Content-Length", request.headers)
