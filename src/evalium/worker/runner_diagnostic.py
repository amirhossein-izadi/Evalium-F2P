"""Identify elapsed time in a child test runner's optional failure report."""

from hashlib import sha256
from pathlib import PurePosixPath
import re
import subprocess
import sys

from ..failure_paths import path_identity

RUN = subprocess.run.__code__
_COMPLETED = subprocess.CompletedProcess
_PYTEST = re.compile(
    r"(?:=+ )?[0-9]+ (?:failed|errors?)(?:, [0-9]+ [a-z]+)* in "
    r"([0-9]{1,4}\.[0-9]{2})s(?: =+)?\n?"
)
_UNITTEST = re.compile(
    r"-{70}\nRan [0-9]+ tests? in ([0-9]{1,4}\.[0-9]{3})s\n\n"
    r"FAILED \((?:errors|failures)=[0-9]+(?:, [a-z ]+=[0-9]+)*\)\n?"
)


def _footer(command, text):
    if len(command) < 3 or command[:2] != (sys.executable, "-m"):
        return None
    if command[2] == "pytest":
        start = text.rfind("\n", 0, len(text) - 1) + 1
        if start and (" ERRORS =" in text[:start] or " FAILURES =" in text[:start]):
            return _PYTEST.fullmatch(text, start)
    if command[2] == "unittest":
        start = text.rfind("\n" + "-" * 70 + "\nRan ")
        if start >= 0:
            return _UNITTEST.fullmatch(text, start + 1)


def _digest(text):
    return sha256(text.encode("utf-8", "surrogatepass")).digest()


def _body_digest(body, cwd):
    # Trust only the child's exact working directory when the worker also
    # observed its creation. Keep the directory ordinal, prefix and every suffix.
    if type(cwd) is str and cwd.startswith("/tmp/") and len(cwd) <= 255:
        identity = path_identity(PurePosixPath(cwd))
        if identity[0] == "path" and identity[1] and not identity[2] and cwd == str(PurePosixPath(cwd)):
            pieces = re.split(r"(?<![\w/.-])" + re.escape(cwd) + r"(?=/)", body)
            if len(pieces) > 1:
                return identity, _digest(repr(pieces))
    return _digest(body)


def report(result, elapsed, cwd=None):
    """Snapshot only hashes. A live run, one stream and a bounded duration are required."""
    if type(result) is not _COMPLETED:
        return None
    args, code = result.args, result.returncode
    if (type(code) is not int or code <= 0 or (type(args) is not list and type(args) is not tuple)
            or not all(type(arg) is str for arg in args)):
        return None
    streams = (result.stdout, result.stderr)
    if any(s is not None and type(s) is not str for s in streams) or sum(map(bool, streams)) != 1:
        return None
    stream = 0 if streams[0] else 1
    text = streams[stream]
    if len(text) > 1024 * 1024:
        return None
    match = _footer(tuple(args), text)
    if not match or float(match[1]) > elapsed + 0.005:
        return None
    # Preserve the full report, even beyond the displayed traceback. Never
    # substitute a placeholder which could collide with literal output.
    return (code, _digest(text), _digest(repr(tuple(args))), stream,
            streams[1 - stream], _body_digest(text[:match.start(1)], cwd), _digest(text[match.end(1):]))


def comparison_key(record, caller, values, message):
    """Only standard integer equality with the complete report as its diagnostic."""
    if not record:
        return None
    frame_id, offset, data = record
    first, second, msg = (values.get(k) for k in ("first", "second", "msg"))
    if (frame_id != id(caller) or type(first) is not int or type(second) is not int
            or type(msg) is not str or (first, second) not in ((data[0], 0), (0, data[0]))
            or len(msg) > 1024 * 1024 or _digest(msg) != data[1]
            or message != "%d != %d : %s" % (first, second, msg)):
        return None
    return offset, first, second, data[2:]
