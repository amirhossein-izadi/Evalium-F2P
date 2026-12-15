"""Recover narrow comparison evidence from live, standard unittest frames."""

from datetime import date
from email.utils import formatdate, parsedate_to_datetime
from hashlib import sha256
import re
from time import time
from unittest import TestCase

_EQUAL = TestCase.assertEqual.__code__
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
    """Abstain on custom messages, chained failures and unrecognized runner layouts."""
    if (type(error) is not AssertionError or error.__cause__ is not None or error.__context__ is not None
            or getattr(error, "__notes__", None) or len(error.args) != 1 or type(error.args[0]) is not str):
        return {}
    caller = None
    while tb is not None:
        code = tb.tb_frame.f_code
        if code is _SET or code is _NOT_IN:
            break
        if code is not _EQUAL:
            caller = tb
        tb = tb.tb_next
    if tb is None or caller is None:
        return {}
    values = tb.tb_frame.f_locals
    if (values.get("msg") is not None or type(values.get("standardMsg")) is not str
            or values["standardMsg"] != error.args[0]
            or tb.tb_next is None or tb.tb_next.tb_frame.f_code is not _FAIL or tb.tb_next.tb_next):
        return {}
    try:
        if code is _SET:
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
    except (ValueError, OverflowError, TypeError, IndexError, OSError):
        # Optional evidence must never prevent the original exception from being scored.
        return {}
