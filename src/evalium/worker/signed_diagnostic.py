"""Observe a clock-bearing operand without interpreting opaque signatures.

This is a request for independent replay, never a substitute fingerprint.
"""

import base64
import binascii
from hashlib import sha256
import re
import time
from unittest import TestCase

from ..failure_paths import exception_fingerprint

_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_TOKEN = re.compile(r"([A-Za-z0-9_-]+)([:.])([A-Za-z0-9]+)\2([A-Za-z0-9_-]+)")
_NOT_IN = TestCase.assertNotIn.__code__
_FAIL = TestCase.fail.__code__
_DECODE = base64.b64decode.__code__


def _clock(stamp, started):
    if stamp.startswith("0") or len(stamp) > 12:
        return None
    for radix in (10, 62):
        seconds = 0
        for char in stamp:
            value = _DIGITS.index(char)
            if value >= radix:
                break
            seconds = seconds * radix + value
        else:
            if int(started) <= seconds <= int(time.time()):
                return radix, seconds
    return None


def _site(tb):
    code = tb.tb_frame.f_code
    return code.co_filename, code.co_firstlineno, tb.tb_lineno, tb.tb_lasti


def _operand(error, tb):
    """Accept only an exact delimiter assertion or the actual strict decoder input."""
    while tb and tb.tb_next and tb.tb_next.tb_next:
        tb = tb.tb_next
    if not tb or not tb.tb_next or tb.tb_next.tb_frame.f_code is not _FAIL:
        return None
    if tb.tb_frame.f_code is _NOT_IN and error.__context__ is None:
        values = tb.tb_frame.f_locals
        value = values.get("container")
        member = values.get("member")
        if (type(value) is str and type(member) is str and member in (":", ".")
                and values.get("msg") is None
                and error.args[0] == "%r unexpectedly found in %r" % (member, value)):
            return value, ("delimiter", member)
        return None

    cause = error.__context__
    if (type(cause) is not binascii.Error or cause.__context__ is not None or cause.__cause__ is not None
            or getattr(cause, "__notes__", None) is not None):
        return None
    origin = cause.__traceback__
    if (not origin or origin.tb_frame is not tb.tb_frame or not origin.tb_next
            or origin.tb_next.tb_next or origin.tb_next.tb_frame.f_code is not _DECODE):
        return None
    decoder = origin.tb_next.tb_frame.f_locals
    data = decoder.get("s")
    if decoder.get("validate") is not True or decoder.get("altchars") is not None or type(data) is not bytes:
        return None
    try:
        value = data.decode("ascii")
    except UnicodeDecodeError:
        return None
    quoted = repr(value)
    if not error.args[0].endswith(quoted):
        return None
    return value, ("strict-base64", error.args[0][:-len(quoted)], _site(origin),
                   _site(origin.tb_next), exception_fingerprint(cause))


def signed_diagnostic(error, tb, started):
    if (type(error) is not AssertionError or error.__cause__ is not None
            or error.__suppress_context__ or getattr(error, "__notes__", None) is not None
            or len(error.args) != 1 or type(error.args[0]) is not str):
        return {}
    item = _operand(error, tb)
    if not item:
        return {}
    value, predicate = item
    match = _TOKEN.fullmatch(value)
    if not match:
        return {}
    payload, separator, stamp, tag = match.groups()
    clock = _clock(stamp, started)
    if not clock or len(tag) not in (27, 43, 64, 86):
        return {}
    # Require canonical unpadded base64url, not a loose substring match.
    raw = base64.urlsafe_b64decode(tag + "=" * (-len(tag) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=") != tag.encode("ascii"):
        return {}
    if predicate[0] == "delimiter" and separator != predicate[1]:
        return {}
    while tb.tb_next and tb.tb_next.tb_frame.f_code not in (_NOT_IN, _FAIL):
        tb = tb.tb_next
    radix, second = clock
    anchor = (predicate, _site(tb), separator, payload, radix, len(tag))
    return {"signed_diagnostic": {
        "anchor": sha256(repr(anchor).encode("utf-8", "surrogatepass")).hexdigest(),
        "second": second, "wire": sha256(value.encode("ascii")).hexdigest(),
    }}
