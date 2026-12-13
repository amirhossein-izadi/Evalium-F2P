"""Record stable failure identities and repository frame evidence."""

import builtins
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


# Match only complete default CPython representations. Preserve ordinary hex
# literals, custom representations and whether two references alias.
_ADDRESS = re.compile(
    r"<(?:memory|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)* object) at (0x[0-9a-f]{8,16})>", re.ASCII,
)


def _without_addresses(message):
    aliases = {}

    def replace(match):
        address = match.group(1)
        index = aliases.setdefault(address, len(aliases))
        return match.group().replace(address, "<addr-%d>" % index)

    return _ADDRESS.sub(replace, message)


_NAMED_TEMP = re.compile(r"/tmp/([a-zA-Z0-9_.-]+[-_.])[a-z0-9_]{8}", re.ASCII)
_IN_MESSAGE = re.compile(
    r"(?<![\w/.-])(/tmp/([a-zA-Z0-9_.-]+[-_.])[a-z0-9_]{8})(/[\w./-]*)", re.ASCII,
)
_temp_directories = set()


def track_temp_directory(event, args):
    """Collect named tempfile events only in the one-observation worker."""
    if event != "tempfile.mkdtemp" or len(args) != 1 or len(_temp_directories) >= 1024:
        return
    path = args[0]
    if type(path) is str and len(path) <= 255 and _NAMED_TEMP.fullmatch(path):
        _temp_directories.add(path)


def _named_temp_paths(message):
    # Preserve distinct directories in one failure, prefix, filename and suffix.
    aliases = {}

    def replace(match):
        name, prefix, child = match.groups()
        if name not in _temp_directories:
            return match.group()
        slot = aliases.setdefault(name, len(aliases))
        marker = "<dir-%d>" % slot
        # Python packages sometimes embed the entire parent basename as an
        # identifier. Only replace that exact alias within its own subtree.
        alias = re.sub(r"\W", "_", name.rsplit("/", 1)[1])
        if alias in child:
            child = re.sub(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])",
                           alias[:-8] + marker, child)
        return "/tmp/" + prefix + marker + child

    result = _IN_MESSAGE.sub(replace, message)
    return "named-temp-v1\0" + result if aliases else message


def failure_fingerprint(message):
    """Hash the complete exception message and notes before display clipping."""
    canonical = normalize_temp_paths(message.rstrip("\r\n"))
    if _temp_directories and "/tmp/" in canonical:
        canonical = _named_temp_paths(canonical)
    if _ADDRESS.search(canonical):
        # Separate normalized reprs from literal placeholder text.
        canonical = "repr-v1\0" + _without_addresses(canonical)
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


def _qualified_type(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


def exception_fields(error):
    kind = type(error)
    return {"exception": kind.__name__, "exception_type": _qualified_type(kind),
            "exception_bases": [cls.__name__ for cls in kind.__mro__],
            "failure_fingerprint": exception_fingerprint(error)}


def traceback_exception_type(name):
    """Python suppresses the builtins module in a formatted traceback."""
    kind = getattr(builtins, name, None)
    return _qualified_type(kind) if isinstance(kind, type) and issubclass(kind, BaseException) else name


def exception_identity(observation):
    name = observation.get("exception_type") or observation.get("exception")
    return traceback_exception_type(name) if isinstance(name, str) else None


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
    return {"exception": type(cause).__name__, "exception_type": _qualified_type(type(cause)),
            "frame": frames[-1]} if frames else None
