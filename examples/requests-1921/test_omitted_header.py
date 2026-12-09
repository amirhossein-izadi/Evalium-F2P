import unittest

from requests import Request, Session


class SessionHeadersTest(unittest.TestCase):
    def test_session_default_set_to_none_is_omitted(self):
        with Session() as session:
            session.headers["Accept-Encoding"] = None
            request = Request("GET", "http://example.org/")
            prepared = session.prepare_request(request)
        self.assertNotIn("Accept-Encoding", prepared.headers)
