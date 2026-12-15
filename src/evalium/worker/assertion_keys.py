"""Conservative operand identities for a few standard-library assertions."""

import re
import sys
from types import CodeType
from unittest.mock import MagicMock, Mock, NonCallableMock
from uuid import UUID, uuid4


def _literal(value, depth=0):
    if type(value) is tuple and depth < 4:
        return all(_literal(item, depth + 1) for item in value)
    return any(type(value) is cls for cls in (str, bytes, int, bool, type(None)))


def membership_key(values):
    """Order cannot affect not-in for ordinary literals. Multiplicity still matters."""
    member, items = values.get("member"), values.get("container")
    if type(items) is not list or not _literal(member) or not all(map(_literal, items)):
        return None
    if member in items and values["standardMsg"] == "%r unexpectedly found in %r" % (member, items):
        return repr(member), sorted(map(repr, items))


def _uses_generator(code):
    # A factory can be declared on a nested class in the test body.
    return "uuid4" in code.co_names or any(
        _uses_generator(child) for child in code.co_consts if type(child) is CodeType
    )


class UUIDOrigins:
    """Observe uuid4 returns only in tests using both uuid4 and assertIsNone."""

    def __init__(self):
        self.seen = {}

    def start(self, code):
        if code and "assertIsNone" in code.co_names and _uses_generator(code) and sys.getprofile() is None:
            sys.setprofile(self)

    def __call__(self, frame, event, result):
        if event != "return" or frame.f_code is not _UUID4 or type(result) is not UUID:
            return
        caller = frame.f_back
        if caller and len(self.seen) < 128:
            site = (caller.f_code.co_filename, caller.f_code.co_firstlineno, caller.f_lasti)
            self.seen[id(result)] = result, site, len(self.seen)

    def stop(self):
        if sys.getprofile() is self:
            sys.setprofile(None)
        self.seen.clear()


_UUID4 = uuid4.__code__


def none_key(values):
    obj, origins = values.get("obj"), sys.getprofile()
    if type(obj) is UUID and obj.version == 4 and type(origins) is UUIDOrigins:
        entry = origins.seen.get(id(obj))
        if entry and entry[0] is obj and values["standardMsg"] == "%r is not None" % obj:
            return entry[1:]


NOT_CALLED = NonCallableMock.assert_not_called.__code__
_MOCK_REPR = re.compile(r"<(MagicMock|Mock)(?: name='[\w.()]+')? id='([0-9]+)'>")


def mock_key(values, message):
    """Bind every replaced id to a direct mock argument, preserving argument aliases."""
    if values.get("msg") != message:
        return None
    obj = values.get("self")
    if not _plain_mock(obj):
        return None
    calls = vars(obj)["_mock_call_args_list"]
    if len(calls) != 1 or vars(obj)["_mock_call_count"] != 1:
        return None
    args, kwargs = calls[0]
    mocks = [arg for arg in (*args, *kwargs.values()) if _plain_mock(arg)]
    matches = list(_MOCK_REPR.finditer(message))
    if not mocks or len(mocks) != len(matches):
        return None
    parts, aliases, start = [], {}, 0
    for arg, match in zip(mocks, matches):
        if str(id(arg)) != match[2] or type(arg).__name__ != match[1]:
            return None
        parts.extend((message[start:match.start(2)], aliases.setdefault(id(arg), len(aliases))))
        start = match.end(2)
    return parts + [message[start:]]


def _plain_mock(value):
    # unittest.mock gives each instance its own subclass.
    bases = type.__getattribute__(type(value), "__bases__")
    return len(bases) == 1 and (bases[0] is MagicMock or bases[0] is Mock)
