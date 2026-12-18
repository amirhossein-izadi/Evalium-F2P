"""Conservative operand identities for a few standard-library assertions."""

import re
import sys
from time import monotonic
from pathlib import PosixPath, PurePosixPath
from types import CodeType
from unittest.mock import MagicMock, Mock, NonCallableMock
from uuid import UUID, uuid4

from ..failure_paths import path_identity
from . import runner_diagnostic
from .factory_identity import factory_codes, match_factory, record_return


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


class AssertionOrigins:
    """Observe only the generators needed by the current test's identity checks."""

    def __init__(self):
        self.seen = {}
        self.factories = {}
        self.runner = None
        self.report = None
        self.started = None

    def start(self, code):
        if not code or sys.getprofile() is not None:
            return
        if "assertIs" in code.co_names:
            self.factories = dict.fromkeys(factory_codes(code))
        if {"assertEqual", "returncode", "run"}.issubset(code.co_names):
            self.runner = code
        if self.runner or self.factories or ("assertIsNone" in code.co_names and _uses_generator(code)):
            sys.setprofile(self)

    def __call__(self, frame, event, result):
        if (self.runner and frame.f_code is runner_diagnostic.RUN
                and frame.f_back and frame.f_back.f_code is self.runner):
            if event == "call":
                # A second invocation makes attribution ambiguous.
                if self.started is not None:
                    self.runner = self.report = None
                else:
                    self.started = monotonic()
            elif event == "return" and self.started is not None:
                kwargs = frame.f_locals.get("kwargs")
                cwd = kwargs.get("cwd") if type(kwargs) is dict else None
                data = runner_diagnostic.report(result, monotonic() - self.started, cwd)
                if data:
                    self.report = id(frame.f_back), frame.f_back.f_lasti, data
            return
        if event != "return":
            return
        code = frame.f_code
        caller = frame.f_back
        if code is _UUID4 and type(result) is UUID and caller and len(self.seen) < 128:
            site = (caller.f_code.co_filename, caller.f_code.co_firstlineno, caller.f_lasti)
            self.seen[id(result)] = result, site, len(self.seen)
        elif self.factories and id(code) in self.factories:
            # A second return from the same factory is ambiguous.
            first = self.factories[id(code)] is None
            self.factories[id(code)] = record_return(frame, result) if first else False

    def stop(self):
        if sys.getprofile() is self:
            sys.setprofile(None)
        self.seen.clear()
        self.factories.clear()
        self.runner = self.report = self.started = None


_UUID4 = uuid4.__code__


def none_key(values):
    obj, origins = values.get("obj"), sys.getprofile()
    if type(obj) is UUID and obj.version == 4 and type(origins) is AssertionOrigins:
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


def factory_key(values, caller):
    """Prove that assertIs compared a local factory with its own single return."""
    origins = sys.getprofile()
    if type(origins) is not AssertionOrigins:
        return None
    return match_factory(values, caller, origins.factories)


def path_set_key(values):
    """An unordered set of exact pathlib values, including the prohibited path."""
    member, items = values["member"], values["container"]
    if not 0 < len(items) <= 128:
        return None

    def supported(path):
        return type(path) is PosixPath or type(path) is PurePosixPath

    if not supported(member) or not all(map(supported, items)) or member not in items:
        return None
    if values["standardMsg"] != "%r unexpectedly found in %r" % (member, items):
        return None

    def key(path):
        return type(path).__name__, path_identity(path)

    return type(items).__name__, key(member), sorted(map(key, items))
