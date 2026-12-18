"""Recover narrow comparison evidence from live, standard unittest frames."""

from datetime import date
from email.utils import formatdate, parsedate_to_datetime
from hashlib import sha256
import re
import sys
from time import time
from unittest import TestCase

from .loopback import ports
from .runner_diagnostic import comparison_key
from .assertion_keys import (NOT_CALLED, AssertionOrigins, factory_key, membership_key,
                             mock_key, none_key, path_set_key)

_IS = TestCase.assertIs.__code__
_NONE = TestCase.assertIsNone.__code__
_EQUAL = TestCase.assertEqual.__code__
_BASE_EQUAL = TestCase._baseAssertEqual.__code__
_STRING_EQUAL = TestCase.assertMultiLineEqual.__code__
_SET = TestCase.assertSetEqual.__code__
_NOT_IN = TestCase.assertNotIn.__code__
_FAIL = TestCase.fail.__code__


def _set_key(values):
    """Keep both operands, including common members, without invoking custom repr."""
    operands = []
    for side in ("set1", "set2"):
        items = values.get(side)
        if type(items) is not set and type(items) is not frozenset:
            return None
        for item in items:
            if not any(type(item) is cls for cls in (str, bytes, int, bool, date, type(None))):
                return None
        operands.append((type(items).__name__, sorted(map(repr, items))))
    return operands


def _response_key(values, started):
    """Only the response clock may vary. The prohibited bytes must be in the body."""
    member, response = values.get("member"), values.get("container")
    if type(member) is not bytes or type(response) is not bytes or not member or started is None:
        return None
    header, sep, body = response.partition(b"\r\n\r\n")
    if not sep or member not in body or response.find(member) < len(header) + len(sep):
        return None
    lines = header.split(b"\r\n")
    if not re.fullmatch(rb"HTTP/1\.[01] [1-5]\d\d [^\r\n]*", lines[0]):
        return None
    index = None
    for i, line in enumerate(lines[1:], 1):
        if not re.fullmatch(rb"[!-9;-~]+:[^\r\n]*", line):
            return None
        if line.partition(b":")[0].lower() == b"date":
            if index is not None:
                return None
            index = i
    if index is None or not re.fullmatch(rb"Date: [A-Z][a-z]{2}, [0-9]{2} [A-Z][a-z]{2} [0-9]{4} [0-9:]{8} GMT", lines[index]):
        return None
    field = lines[index][6:].decode("ascii")
    instant = parsedate_to_datetime(field).timestamp()
    if not int(started) <= instant <= int(time()) or formatdate(instant, usegmt=True) != field:
        return None
    lines[index] = None
    return member, lines, body


def assertion_evidence(error, tb, started=None):
    """Abstain on unknown diagnostics, chained failures and unfamiliar runner layouts."""
    if (type(error) is not AssertionError or error.__cause__ is not None or error.__context__ is not None
            or getattr(error, "__notes__", None) or len(error.args) != 1 or type(error.args[0]) is not str):
        return {}
    caller = None
    while tb is not None:
        code = tb.tb_frame.f_code
        if code is _IS or code is _SET or code is _NOT_IN or code is _NONE or code is NOT_CALLED:
            break
        if code is _EQUAL and tb.tb_next:
            comparison = tb.tb_next.tb_frame.f_code
            if comparison is _STRING_EQUAL or comparison is _BASE_EQUAL:
                break
        if code is not _EQUAL:
            caller = tb
        tb = tb.tb_next
    if tb is None or caller is None:
        return {}
    values = tb.tb_frame.f_locals
    paths = code is _NOT_IN and (type(values.get("container")) is set or type(values.get("container")) is frozenset)
    runner = code is _EQUAL and tb.tb_next.tb_frame.f_code is _BASE_EQUAL
    if runner:
        origins = sys.getprofile()
        if tb.tb_next.tb_next or type(origins) is not AssertionOrigins:
            return {}
    elif code is _EQUAL:
        # Only the optional diagnostic may contain an incidental endpoint.
        # Keep both operands verbatim, even if one contains that same URL.
        first, second, msg = (values.get(k) for k in ("first", "second", "msg"))
        end = tb.tb_next.tb_next
        if (not all(type(x) is str for x in (first, second, msg)) or not msg
                or not end or end.tb_frame.f_code is not _FAIL or end.tb_next
                or not error.args[0].endswith(" : " + msg)):
            return {}
    elif code is not NOT_CALLED:
        standard, msg = values.get("standardMsg"), values.get("msg")
        if (type(standard) is not str or tb.tb_next is None
                or tb.tb_next.tb_frame.f_code is not _FAIL or tb.tb_next.tb_next):
            return {}
        if msg is not None:
            if not paths or type(msg) is not str:
                return {}
            standard += " : " + msg
        if standard != error.args[0]:
            return {}
    try:
        if runner:
            scope = "runner-duration-v1"
            key = comparison_key(origins.report, caller.tb_frame, values, error.args[0])
        elif code is _EQUAL:
            diagnostic = ports.diagnostic(msg)
            if diagnostic is None:
                return {}
            scope = "loopback-diagnostic-v1"
            key = first, second, error.args[0][:-len(msg)], diagnostic
        elif code is NOT_CALLED:
            scope, key = "mock-call-v1", mock_key(values, error.args[0]) if tb.tb_next is None else None
        elif code is _IS:
            scope, key = "factory-identity-v1", factory_key(values, caller.tb_frame)
        elif paths:
            scope, key = "path-set-membership-v1", path_set_key(values)
            if key is not None:
                key = key, msg
        elif code is _NONE:
            scope, key = "generated-uuid-none-v1", none_key(values)
        elif code is _NOT_IN and type(values.get("container")) is list:
            scope, key = "list-membership-v1", membership_key(values)
        elif code is _SET:
            scope, key = "unordered-set-v1", _set_key(values)
        else:
            scope, key = "http-body-v1", _response_key(values, started)
        if key is None:
            return {}
        # A single source line can include multiple assertions.
        site = caller.tb_frame.f_code
        evidence = (scope, site.co_filename, site.co_firstlineno, caller.tb_lineno, caller.tb_lasti, key)
        return {"assertion_scope": scope,
                "assertion_fingerprint": sha256(repr(evidence).encode("utf-8", "surrogatepass")).hexdigest()}
    except (ValueError, OverflowError, TypeError, LookupError, OSError, AttributeError):
        # Optional evidence must never prevent the original exception from being scored.
        return {}
