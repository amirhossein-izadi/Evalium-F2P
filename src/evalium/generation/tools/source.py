import json
from pathlib import Path
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, model_validator

from ...observability import span
from .base_examples import corpus_for
from .feedback import Feedback
from .pagination import (
    DEFAULT_PAGE_LINES, MAX_FILE_PAGE_CHARS, MAX_FILE_PAGE_LINES, SOURCE_PAGE_LINES,
    read_file_page, source_page,
)

FILE_LINES = (
    f"Number of lines. Use {DEFAULT_PAGE_LINES} for a focused read or request up to {MAX_FILE_PAGE_LINES} "
    f"for a contiguous function or related definitions. File pages grow with the request, up to "
    f"{MAX_FILE_PAGE_CHARS} characters. Path lists stop at {SOURCE_PAGE_LINES}. Follow next_start if present."
)


class ReadSource(Action):
    path: str
    start: int = Field(default=1, ge=1)
    lines: int = Field(default=DEFAULT_PAGE_LINES, ge=1, description=FILE_LINES)
    column: int = Field(default=1, ge=1, description="First character column when continuing a long line")


class InspectSource(ReadSource):
    path: str | None = Field(default=None, max_length=500,
                             description="Repository-relative source path or old test/documentation path")
    start: int = Field(default=1, ge=1, le=2_000_000)
    symbol: str | None = Field(default=None, min_length=1, max_length=180,
                               description="Python definition such as package.module.Class.method")
    revision: Literal["base", "head"] = Field(default="base", description="Snapshot to inspect")

    @model_validator(mode="after")
    def require_target(self):
        if self.path is None and self.symbol is None:
            raise ValueError("Provide a path, a symbol, or both")
        return self


class SourceReader(ToolExecutor):
    def __init__(self, root: Path, allowed: list[str]):
        self.root = root
        self.allowed = sorted(set(allowed))

    def _paths(self, action):
        start = action.start - 1
        count = min(action.lines, SOURCE_PAGE_LINES)
        paths = self.allowed[start:start + count + 1]
        return Feedback(payload=source_page(paths, start=action.start, count=count, header="Available files:\n", show_next=True))

    @span("tool.read_source")
    def __call__(self, action: ReadSource, conversation=None) -> Feedback:
        if action.path not in self.allowed:
            return self._paths(action)
        path = (self.root / action.path).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            return Feedback(payload="Source is outside the available tree.")
        return _read(path, action)


class InspectSourceReader(SourceReader):
    def __init__(self, base, head, allowed, preferred, *, class_summaries=False):
        from .symbols import SymbolIndex

        super().__init__(Path(head), allowed)
        self.index = SymbolIndex(base, head, allowed, preferred, class_summaries=class_summaries)

    @span("tool.inspect_source")
    def __call__(self, action: InspectSource, conversation=None):
        from .symbols import production_path

        if action.symbol:
            return Feedback(payload=json.dumps(self.index.lookup(
                action.symbol, revision=action.revision, path=action.path,
            ), ensure_ascii=False))
        if action.path == "":
            return self._paths(action)
        relative = Path(action.path)
        root = self.index.roots[action.revision]
        path = root / relative
        if action.revision == "head":
            permitted = relative in self.index.allowed
        else:
            permitted = production_path(relative) or (
                not relative.is_absolute()
                and not any(part.startswith(".") for part in relative.parts)
                and (corpus_for(relative) is not None or relative.name == "conftest.py")
            )
        if not permitted:
            return Feedback(payload="Path is outside the permitted snapshot scope.")
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                return Feedback(payload="Source path is unavailable in this snapshot.")
        except (OSError, RuntimeError):
            return Feedback(payload="Source path is unavailable in this snapshot.")
        return _read(path, action, header=f"{action.revision} {relative.as_posix()}\n")


def _read(path, action, *, header=""):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            page = read_file_page(stream, start=action.start, count=action.lines,
                                  column=action.column, header=header)
    except (OSError, ValueError):
        return Feedback(payload="Source path is unavailable in this snapshot.")
    return Feedback(payload=page)


class ReadSourceTool(ToolDefinition[ReadSource, Feedback]):
    @classmethod
    def create(cls, conv_state, root, allowed, base=None, preferred=(), class_summaries=False):
        continuation = (" For a paged result, use next_start and next_column (if present) with the same "
                        "path and revision. An empty path lists the allowed paths.")
        if base is not None:
            description = ("Inspect a Python symbol or numbered lines. Look up old test helpers and read "
                           "docs by path on base. Head reads are limited to allowlisted production. A symbol "
                           "lookup yields signatures, source locations and bounded excerpts. Continue a symbol excerpt by path.")
            if class_summaries:
                description += " Class lookup summarizes members and includes constructor source where it fits."
            return [cls(description=description + continuation,
                        action_type=InspectSource, observation_type=Feedback,
                        executor=InspectSourceReader(base, root, allowed, preferred, class_summaries=class_summaries))]
        return [cls(description="Read numbered lines from a permitted source or pre-PR test file." + continuation,
                    action_type=ReadSource, observation_type=Feedback, executor=SourceReader(Path(root), allowed))]
