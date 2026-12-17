"""Record stable failure identities and repository frame evidence."""

import builtins
import os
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


_NESTED_TEMP = re.compile(r"tmp[a-z0-9_]{8}", re.ASCII)
_TEMP_ROOT = r"/tmp/(tmp|[a-zA-Z0-9_.-]+[-_.])[a-z0-9_]{8}"
_NAMED_TEMP = re.compile(_TEMP_ROOT, re.ASCII)
# unittest may render a diagnostic as repr(text). A single escaped line break
# is a boundary only for a directory observed by the current worker.
_IN_MESSAGE = re.compile(
    r"(?:(?<![\w/.-])|(?<=(?<!\\)\\[nrt]))(" + _TEMP_ROOT + r")(/[\w./-]*)", re.ASCII,
)
_temp_directories = {}
_temp_files = set()
# Keep the suffix and the caller's prefix. Never infer a temp file from
# its spelling alone, even when it looks like a default tempfile name.
_FILE = re.compile(_TEMP_ROOT + r"((?:\.[a-zA-Z0-9_-]+)*)", re.ASCII)
_FILE_TOKEN = re.compile(
    r"(?:(?<![\w/.-])|(?<=(?<!\\)\\[nrt]))(?:/tmp/)?[\w.-]+(?![\w/.-])", re.ASCII,
)


def track_temp_directory(event, args):
    """Collect named tempfile events only in the one-observation worker."""
    if event not in ("tempfile.mkdtemp", "tempfile.mkstemp") or len(args) != 1:
        return
    path = args[0]
    if type(path) is not str or len(path) > 255:
        return
    if event == "tempfile.mkstemp":
        if len(_temp_files) < 1024 and _FILE.fullmatch(path):
            _temp_files.add(path)
        return
    if len(_temp_directories) >= 1024:
        return
    parent, _, leaf = path.rpartition("/")
    if _NAMED_TEMP.fullmatch(path) or (parent in _temp_directories and _NESTED_TEMP.fullmatch(leaf)):
        _temp_directories.setdefault(path, len(_temp_directories))


def path_identity(path):
    """Preserve creation order and every unobserved component of a Path operand."""
    parts = path.parts
    if len(parts) < 3 or parts[:2] != ("/", "tmp"):
        return ("literal", str(path))
    key = []
    parent = "/tmp"
    for part in parts[2:]:
        parent += "/" + part
        if parent not in _temp_directories:
            break
        key.append((part[:-8], _temp_directories[parent]))
    return ("path", tuple(key), parts[2 + len(key):])


def _named_temp_paths(message):
    # Preserve distinct directories in one failure, prefix, filename and suffix.
    aliases = {}

    nested = {}

    def replace(match):
        name, prefix, child = match.groups()
        if name not in _temp_directories:
            return match.group()
        slot = aliases.setdefault(name, len(aliases))
        marker = "<dir-%d>" % slot
        # Normalize a chain only if this worker observed every mkdtemp event.
        # Unregistered lookalikes and terminal filenames remain literal.
        parts = child.split("/")
        parent = name
        for index in range(1, len(parts) - 1):
            parent += "/" + parts[index]
            if parent not in _temp_directories:
                break
            parts[index] = "tmp<child-%d>" % nested.setdefault(parent, len(nested))
        child = "/".join(parts)
        # Python packages sometimes embed the entire parent basename as an
        # identifier. Only replace that exact alias within its own subtree.
        alias = re.sub(r"\W", "_", name.rsplit("/", 1)[1])
        if alias in child:
            child = re.sub(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])",
                           alias[:-8] + marker, child)
        return "/tmp/" + prefix + marker + child

    result = _IN_MESSAGE.sub(replace, message)
    if nested:
        return "nested-temp-v1\0" + result
    return "named-temp-v1\0" + result if aliases else message


def _observed_files(message):
    """Bind basename/module aliases only to a full path in this diagnostic."""
    names = {}
    for match in _FILE_TOKEN.finditer(message):
        path = match.group()
        if path not in _temp_files or path in names:
            continue
        prefix, suffix = _FILE.fullmatch(path).groups()
        stem = path[5:len(path) - len(suffix)]
        marker = prefix + "<file-%d>" % len(names)
        names[path] = "/tmp/" + marker + suffix
        for name, value in ((stem, marker), (stem + suffix, marker + suffix)):
            if names.setdefault(name, value) != value:
                names[name] = None  # ambiguous shorthand
    if not names:
        return message
    return "temp-file-v1\0" + _FILE_TOKEN.sub(lambda m: names.get(m.group()) or m.group(), message)


def failure_fingerprint(message):
    """Hash the complete exception message and notes before display clipping."""
    canonical = normalize_temp_paths(message.rstrip("\r\n"))
    if _temp_files and "/tmp/" in canonical:
        canonical = _observed_files(canonical)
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


_MESSAGE_ID = re.compile(r"<[0-9]{11,13}\.[0-9]+\.[0-9]{1,20}@([^@<>\s]+)>")


def _mail_domain_error(error):
    """Anchor a header encoding failure to its domain, never to a random local id."""
    if type(error) is not UnicodeEncodeError or type(error.object) is not str:
        return None
    match = _MESSAGE_ID.fullmatch(error.object)
    if not match or not match.start(1) <= error.start < error.end <= match.end(1):
        return None
    if match.string.split(".", 2)[1] != str(os.getpid()):
        return None
    tb = error.__traceback__
    if not tb:
        return None
    while tb.tb_next:
        tb = tb.tb_next
    frame = tb.tb_frame
    if frame.f_globals.get("__name__") != "email.header" or frame.f_code.co_name != "append":
        return None
    # Retain exact codec, offending text, suffix, relative offsets, reason and notes.
    return ("mail-domain-v1", error.encoding, match[1], error.start - match.start(1),
            error.end - match.start(1), error.reason, getattr(error, "__notes__", ()))


def exception_fingerprint(error):
    domain_error = _mail_domain_error(error)
    if domain_error:
        return sha256(repr(domain_error).encode("utf-8", errors="surrogatepass")).hexdigest()
    lines = traceback.format_exception_only(type(error), error)
    # SyntaxError renders location and source lines before the exception header.
    formatted = dropwhile(lambda line: line[:1].isspace(), lines)
    header = next(formatted)[:-1]
    return traceback_fingerprint(header, "".join(formatted))


def _qualified_type(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


_UNEXPECTED_KEYWORD = re.compile(
    r".+\(\) got an unexpected keyword argument '[^'\n]+'"
)


def _wrapped_keyword_failure(error):
    """Identify a call rejected before entry and re-raised in the same test frame."""
    if type(error) is not AssertionError:
        return False
    cause = error.__cause__
    if cause is None and not error.__suppress_context__:
        cause = error.__context__
    if type(cause) is not TypeError or not _UNEXPECTED_KEYWORD.fullmatch(str(cause)):
        return False
    origin = cause.__traceback__
    if origin is None or origin.tb_next is not None:
        return False
    # A real exception inside a callee has another frame. An unrelated
    # assertion in an except block is insufficient without an explicit
    # chain or the original diagnostic embedded in the assertion.
    frames = traceback.walk_tb(error.__traceback__) if error.__traceback__ else ()
    return (cause is error.__cause__ or str(cause) in str(error)) and any(
        frame is origin.tb_frame for frame, _ in frames
    )


def _assertion_chain(error):
    """A fixed outer fail() message must not hide a different underlying exception."""
    seen = {id(error)}
    chain = []
    while True:
        direct = error.__cause__ is not None
        cause = error.__cause__ if direct or error.__suppress_context__ else error.__context__
        if cause is None or id(cause) in seen:
            return chain
        seen.add(id(cause))
        tb = cause.__traceback__
        while tb and tb.tb_next:
            tb = tb.tb_next
        site = (tb.tb_frame.f_code.co_filename, tb.tb_frame.f_code.co_name,
                tb.tb_lineno, tb.tb_lasti) if tb else None
        chain.append((direct, _qualified_type(type(cause)), site, exception_fingerprint(cause)))
        error = cause


def exception_fields(error):
    kind = type(error)
    fields = {"exception": kind.__name__, "exception_type": _qualified_type(kind),
              "exception_bases": [cls.__name__ for cls in kind.__mro__],
              "failure_fingerprint": exception_fingerprint(error)}
    if _mail_domain_error(error):
        fields["fingerprint_scope"] = "mail-domain-v1"
        fields["exact_message_sha256"] = failure_fingerprint(str(error))
    if kind is AssertionError:
        chain = _assertion_chain(error)
        if chain:
            fields["fingerprint_scope"] = "assertion-chain-v1"
            fields["exact_message_sha256"] = fields["failure_fingerprint"]
            identity = (fields["fingerprint_scope"], fields["failure_fingerprint"], chain)
            fields["failure_fingerprint"] = sha256(repr(identity).encode("utf-8", "surrogatepass")).hexdigest()
    if _wrapped_keyword_failure(error):
        fields["wrapped_call_error"] = "unexpected_keyword"
    return fields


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


def setup_or_runtime_error(observation):
    """Reject environmental errors even when they originate inside a product call."""
    return bool(set(observation.get("exception_bases", [])) & {
            "ImportError", "SyntaxError", "MemoryError", "OSError", "RecursionError"} or observation.get("exception") in {
        "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError", "TabError", "MemoryError",
        "PermissionError", "FileNotFoundError", "OSError", "TimeoutError", "ConnectionError", "RecursionError",
        "ConnectionRefusedError", "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
    })
