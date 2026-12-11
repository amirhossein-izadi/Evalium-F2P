"""Record stable failure identities and repository frame evidence."""

from hashlib import sha256
from itertools import dropwhile
from pathlib import PurePosixPath
import re
import traceback

# Assertion messages can include either actual ANSI color or its repr.
_TEMP_DIRECTORY = re.compile(
    r"((?:\x1b|\\x1b)\[[0-9;]*m|(?<![\w/.-]))/tmp/tmp[a-z0-9_]{8}(?=/)", re.ASCII,
)


def normalize_temp_paths(message):
    return _TEMP_DIRECTORY.sub(r"\g<1>/tmp/<tempdir>", message)


def failure_fingerprint(message):
    """Hash the complete exception message and notes before display clipping."""
    canonical = normalize_temp_paths(message.rstrip("\r\n"))
    return sha256(canonical.encode("utf-8", errors="surrogatepass")).hexdigest()


def traceback_fingerprint(header, continuation):
    """Hash the exception text beneath its type, using the same rule for every runner."""
    _, separator, message = header.partition(":")
    if message.startswith(" "):
        message = message[1:]
    return failure_fingerprint(message + "\n" + continuation if separator else continuation)


def exception_fingerprint(error):
    lines = traceback.format_exception_only(type(error), error)
    # SyntaxError renders location and source lines before the exception header.
    formatted = dropwhile(lambda line: line[:1].isspace(), lines)
    header = next(formatted)[:-1]
    return traceback_fingerprint(header, "".join(formatted))


def production_frames(frames):
    result = []
    for filename, line, function in frames:
        path = PurePosixPath(filename)
        if path.parts[:2] not in {("/", "repo"), ("/", "testbed")}:
            continue
        if ({"tests", "testing", "test"} & set(path.parts[2:]) or path.name.startswith("test_")
                or path.name.endswith("_test.py") or path.name in {"test.py", "tests.py", "conftest.py"}):
            continue
        result.append({"path": "/".join(path.parts[2:]), "line": int(line), "function": function})
    return result[-4:]


def causal_product_exception(error):
    """Capture the immediate visible exception cause before formatting a traceback."""
    cause = error.__cause__
    if cause is None and not error.__suppress_context__:
        cause = error.__context__
    if cause is None:
        return None
    frames = production_frames(
        (frame.filename, frame.lineno, frame.name) for frame in traceback.extract_tb(cause.__traceback__)
    )
    return {"exception": type(cause).__name__, "frame": frames[-1]} if frames else None
