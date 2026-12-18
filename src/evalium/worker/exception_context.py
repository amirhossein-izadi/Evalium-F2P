"""Classify exception chains and product frames in the host and isolated worker."""
import builtins
from pathlib import PurePosixPath
import re
import traceback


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
