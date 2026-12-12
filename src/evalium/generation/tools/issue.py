"""Expose the full public report when the initial writer prompt abbreviates it."""

from io import StringIO

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field

from ...observability import span
from .feedback import Feedback
from .pagination import DEFAULT_PAGE_LINES, LINE_REQUEST, read_source_page


class ReadIssue(Action):
    start: int = Field(default=1, ge=1, description="First issue line to read")
    lines: int = Field(default=DEFAULT_PAGE_LINES, ge=1, description=LINE_REQUEST)
    column: int = Field(default=1, ge=1, description="First character column for a long line")


class IssueReader(ToolExecutor):
    def __init__(self, issue):
        self.issue = issue

    @span("tool.read_issue")
    def __call__(self, action: ReadIssue, conversation=None):
        return Feedback(payload=read_source_page(
            StringIO(self.issue), start=action.start, count=action.lines, column=action.column,
            header="Full public issue report\n",
        ))


class ReadIssueTool(ToolDefinition[ReadIssue, Feedback]):
    @classmethod
    def create(cls, conv_state, issue):
        return [cls(description="Read numbered lines of the full public issue, including text omitted from the prompt. "
                    "Continue from next_start and next_column when shown, or from the next line number.",
                    action_type=ReadIssue, observation_type=Feedback, executor=IssueReader(issue))]
