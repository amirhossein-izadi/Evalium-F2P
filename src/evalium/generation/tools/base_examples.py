"""Read-only evidence retrieval from the exported base commit."""
from functools import cached_property
import json
import os
from pathlib import Path
from typing import Annotated, Literal

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, StringConstraints

from ...observability import span
from .feedback import Feedback


class FindBaseExamples(Action):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)] = Field(
        description="Literal API name, assertion fragment or phrase to find, ignoring case")
    corpus: Literal["tests", "docs"]
    path: str | None = Field(default=None, max_length=500, description="Optionally restrict to one exact repository path")
    context_lines: int = Field(default=2, ge=0, le=4, description="Lines of context on either side")


def corpus_for(path):
    directories = {part.lower() for part in path.parts[:-1]}
    name = path.name.lower()
    if path.suffix.lower() in {".md", ".rst"} and (
            directories & {"doc", "docs", "documentation"} or name.startswith("readme.")):
        return "docs"
    if path.suffix == ".py" and (directories & {"test", "tests", "testing"} or name.startswith("test_")
                                 or name.endswith("_test.py") or name == "tests.py"):
        return "tests"
    return None


class BaseExamples(ToolExecutor):
    MAX_FILE_BYTES = 1024 * 1024
    MAX_SCAN_BYTES = 32 * 1024 * 1024
    MAX_RESULTS = 4

    def __init__(self, base, preferred_modules=()):
        self.base = Path(base).resolve(strict=True)
        self.preferred_modules = tuple(Path(name) for name in preferred_modules if str(name).endswith(".py"))

    @cached_property
    def files(self):
        files = {"docs": [], "tests": []}
        for directory, dirs, names in os.walk(self.base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            folder = Path(directory)
            for name in sorted(names):
                path = folder / name
                relative = path.relative_to(self.base)
                corpus = corpus_for(relative)
                if corpus and not name.startswith(".") and not path.is_symlink() and path.is_file():
                    files[corpus].append(relative.as_posix())
        if self.preferred_modules:
            def rank(name):
                test = Path(name)
                return min((test.stem != "test_" + module.stem,
                            -len(set(test.parent.parts) & set(module.parent.parts)), name)
                           for module in self.preferred_modules)
            files["tests"].sort(key=rank)
        return files

    @span("tool.find_base_examples")
    def __call__(self, action: FindBaseExamples, conversation=None):
        paths = self.files[action.corpus]
        if action.path is not None:
            if action.path not in paths:
                return Feedback(payload=json.dumps({"revision": "base", "status": "path_outside_corpus", "matches": []}))
            paths = [action.path]
        matches = []
        scanned = skipped = 0
        status = "exhausted"
        needle = action.query.lower()
        for relative in paths:
            path = self.base / relative
            try:
                size = path.stat().st_size
                if size > self.MAX_FILE_BYTES:
                    skipped += 1
                    continue
                if scanned + size > self.MAX_SCAN_BYTES:
                    status = "scan_limit"
                    break
                data = path.read_bytes()
            except OSError:
                skipped += 1
                continue
            scanned += len(data)
            if b"\x00" in data:
                skipped += 1
                continue
            lines = data.decode("utf-8", errors="replace").splitlines()
            previous_end = 0
            for number, line in enumerate(lines, 1):
                pos = line.lower().find(needle)
                if pos < 0 or number <= previous_end:
                    continue
                start = max(1, number - action.context_lines)
                previous_end = min(len(lines), number + action.context_lines)
                excerpt = [value[:160] for value in lines[start - 1:previous_end]]
                # Preserve the hit even on a long line. The other lines start at column one.
                column = min(max(0, pos - 20), max(0, len(line) - 160))
                excerpt[number - start] = line[column:column + 160]
                matches.append({"path": relative, "line": number, "start_line": start,
                                "match_excerpt_start_column": column + 1, "lines": excerpt})
                if len(matches) == self.MAX_RESULTS:
                    status = "result_limit"
                    break
            if status == "result_limit":
                break
        return Feedback(payload=json.dumps({"revision": "base", "corpus": action.corpus, "status": status,
                                            "skipped_files": skipped, "matches": matches}, ensure_ascii=False))


class FindBaseExamplesTool(ToolDefinition[FindBaseExamples, Feedback]):
    @classmethod
    def create(cls, conv_state, base):
        return [cls(description="Search old tests or documentation at the PR's base commit for concrete API usage "
                                "and expectations. Returns up to four cited excerpts. Refine the literal or path "
                                "if the search hits a limit. Check the issue before adopting an old expectation.",
                    action_type=FindBaseExamples, observation_type=Feedback, executor=BaseExamples(base))]
