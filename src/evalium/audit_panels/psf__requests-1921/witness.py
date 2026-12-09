import unittest
import requests


class HeaderMergeTest(unittest.TestCase):
    def test_session_drops_none_values_but_keeps_empty_strings(self):
        session = requests.Session()
        session.trust_env = False
        session.headers.update({
            "Accept-Encoding": None,
            "X-Optional": None,
            "X-Empty": "",
        })
        prepared = session.prepare_request(requests.Request("GET", "http://example.com/"))
        self.assertNotIn("Accept-Encoding", prepared.headers)
        self.assertNotIn("X-Optional", prepared.headers)
        self.assertIn("X-Empty", prepared.headers)
        self.assertEqual(prepared.headers["X-Empty"], "")
