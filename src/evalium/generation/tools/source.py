import json
from itertools import islice
from pathlib import Path
from typing import Literal

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, model_validator

from ...observability import span
from .base_examples import corpus_for
from .feedback import Feedback


class ReadSource(Action):
    path: str
    start: int = Field(default=1, ge=1)
    lines: int = Field(default=100, ge=1, le=100, description="Number of lines to read")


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
        self.allowed = allowed

    @span("tool.read_source")
    def __call__(self, action: ReadSource, conversation=None) -> Feedback:
        if action.path not in self.allowed:
            return Feedback(payload="Available files: " + ", ".join(sorted(self.allowed)))
        path = (self.root / action.path).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            return Feedback(payload="Source is outside the available tree.")
        lines = path.read_text(errors="replace").splitlines()
        start = action.start - 1
        listing = enumerate(lines[start : start + action.lines], action.start)
        return Feedback(payload="\n".join(f"{i}: {line}" for i, line in listing)[:9000])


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
            if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1024 * 1024:
                return Feedback(payload="Source path is unavailable in this snapshot.")
            with path.open(encoding="utf-8", errors="replace") as stream:
                rows = enumerate(islice(stream, action.start - 1, action.start + action.lines - 1), action.start)
                payload = "\n".join(f"{number}: {line.rstrip()[:500]}" for number, line in rows)[:9000]
        except (OSError, RuntimeError):
            return Feedback(payload="Source path is unavailable in this snapshot.")
        return Feedback(payload=f"{action.revision} {relative.as_posix()}\n" + payload)


class ReadSourceTool(ToolDefinition[ReadSource, Feedback]):
    @classmethod
    def create(cls, conv_state, root, allowed, base=None, preferred=(), class_summaries=False):
        if base is not None:
            description = ("Inspect a production symbol or numbered lines. Read cited old tests and "
                           "docs by path on base. Head reads are limited to allowlisted production. A symbol "
                           "lookup yields signatures, source locations and bounded excerpts.")
            if class_summaries:
                description += " Class lookup summarizes members and includes constructor source where it fits."
            return [cls(description=description,
                        action_type=InspectSource, observation_type=Feedback,
                        executor=InspectSourceReader(base, root, allowed, preferred, class_summaries=class_summaries))]
        return [cls(description="Read a slice of a permitted source or pre-PR test file.",
                    action_type=ReadSource, observation_type=Feedback, executor=SourceReader(Path(root), allowed))]
