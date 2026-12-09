from pathlib import Path

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field

from ...observability import span
from .feedback import Feedback


class ReadSource(Action):
    path: str
    start: int = Field(default=1, ge=1)
    lines: int = Field(default=100, ge=1, le=100, description="Number of lines to read")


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


class ReadSourceTool(ToolDefinition[ReadSource, Feedback]):
    @classmethod
    def create(cls, conv_state, root, allowed):
        return [cls(description="Read a slice of a permitted source or pre-PR test file.",
                    action_type=ReadSource, observation_type=Feedback, executor=SourceReader(Path(root), allowed))]
