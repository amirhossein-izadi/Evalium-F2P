"""Read-only evidence retrieval from the exported base commit."""
import ast
from functools import cached_property
import json
import os
import tokenize
from pathlib import Path
from typing import Annotated, Literal

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field, StringConstraints

from ...observability import span
from .feedback import Feedback
from .pagination import block_lines

CONTEXT_RADIUS = 10


class FindBaseExamples(Action):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)] = Field(
        description="Literal API name, assertion fragment or phrase to find, ignoring case")
    corpus: Literal["tests", "docs"]
    path: str | None = Field(default=None, max_length=500, description="Optionally restrict to one exact repository path")
    context_lines: int = Field(default=2, ge=0, description=(
        f"Text search context per side. Up to {CONTEXT_RADIUS} lines are shown. "
        "Use read_source on permitted files for more."
    ))


class FindGroundedExamples(FindBaseExamples):
    mode: Literal["text", "call"] = Field(default="call",
                                          description="Call mode returns invocation and setup. Text mode uses context_lines.")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)] = Field(
        description="Python symbol for call mode or literal text for text mode")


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

    def is_call_example(self, match, symbol):
        """Reject comments, definitions and substring hits from the literal search."""
        relative = Path(match["path"])
        if relative.as_posix() not in self.files["tests"]:
            return False
        parsed = self._setup_module(relative)
        if parsed is None:
            return False
        for node in ast.walk(parsed[0]):
            if not isinstance(node, ast.Call) or node.func.end_lineno != match["line"]:
                continue
            func = node.func
            if ((isinstance(func, ast.Name) and func.id == symbol)
                    or (isinstance(func, ast.Attribute) and func.attr == symbol)):
                return True
        return False

    def setup_evidence(self, match):
        """Cite setup for one matched line without importing repository code."""
        relative = Path(match["path"])
        if relative.as_posix() not in self.files["tests"]:
            return []
        parsed = self._setup_module(relative)
        if parsed is None:
            return []
        module, lines = parsed
        number = match["line"]
        # Use the smallest statement at the hit, so a function header cannot
        # pull in the imports and fixtures of an unrelated test further down.
        statements = [n for n in ast.walk(module) if isinstance(n, ast.stmt)
                      and n.lineno <= number <= n.end_lineno
                      and not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        if not statements:
            return []
        statement = min(statements, key=lambda n: n.end_lineno - n.lineno)
        names = {n.id for n in ast.walk(statement) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        enclosing = [n for n in ast.walk(module) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.lineno <= number <= n.end_lineno]
        fixtures = set()
        if enclosing:
            test = min(enclosing, key=lambda n: n.end_lineno - n.lineno)
            if test.name.startswith("test"):
                fixtures = {a.arg for a in (*test.args.args, *test.args.kwonlyargs)} & names

        evidence = []
        if fixtures:
            # Nearest definitions win. Never follow imports, plugins, symlinks
            # or conftests outside the base tree to discover more fixtures.
            parents = list(relative.parents)[:4]
            for source in [relative, *(parent / "conftest.py" for parent in parents)]:
                scope = parsed if source == relative else self._setup_module(source)
                if scope is None:
                    continue
                for name, definition, decorator in _fixture_defs(scope[0]):
                    if name in fixtures:
                        evidence.append(_citation("fixture", source, scope[1], decorator.lineno, definition.end_lineno))
                        fixtures.remove(name)
                        if len(evidence) == 3:
                            return evidence
                if not fixtures:
                    break
        for node in module.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (item.asname or item.name.split(".")[0]) in names for item in node.names
            ):
                evidence.append(_citation("import", relative, lines, node.lineno, node.end_lineno))
                if len(evidence) == 3:
                    break
        return evidence

    def _setup_module(self, relative):
        path = self.base / relative
        try:
            if not path.is_relative_to(self.base) or path.resolve(strict=True) != path:
                return None
            if not path.is_file() or path.stat().st_size > 192 * 1024:
                return None
            with tokenize.open(path) as stream:
                source = stream.read()
            return ast.parse(source), source.splitlines()
        except (OSError, RuntimeError, SyntaxError, UnicodeError, ValueError):
            return None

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
        radius = min(action.context_lines, CONTEXT_RADIUS)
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
                start = max(1, number - radius)
                previous_end = min(len(lines), number + radius)
                matches.append({"path": relative, "line": number,
                                **_match_excerpt(lines, start, previous_end, number, pos)})
                if len(matches) == self.MAX_RESULTS:
                    status = "result_limit"
                    break
            if status == "result_limit":
                break
        result = {"revision": "base", "corpus": action.corpus, "status": status,
                  "skipped_files": skipped, "matches": matches}
        if matches and radius < action.context_lines:
            result.update(context_limit_per_side=radius, requested_context_lines=action.context_lines,
                          continuation="For permitted paths use read_source on base around the match line.")
        return Feedback(payload=json.dumps(result, ensure_ascii=False))


class GroundedExamples(BaseExamples):
    @span("tool.find_grounded_examples")
    def __call__(self, action: FindGroundedExamples, conversation=None):
        if action.mode == "text" or action.corpus == "docs":
            return super().__call__(action, conversation)
        from .call_examples import call_examples

        result = call_examples(self, action.query, path=action.path)
        return Feedback(payload=json.dumps(result, ensure_ascii=False))


def _fixture_defs(module):
    imports = {alias.asname or alias.name: alias.name for node in module.body if isinstance(node, ast.Import)
               for alias in node.names}
    direct = {alias.asname or alias.name for node in module.body if isinstance(node, ast.ImportFrom)
              and node.module == "pytest" for alias in node.names if alias.name == "fixture"}
    for node in module.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            func = decorator.func if isinstance(decorator, ast.Call) else decorator
            if not ((isinstance(func, ast.Name) and func.id in direct) or
                    (isinstance(func, ast.Attribute) and func.attr == "fixture" and
                     isinstance(func.value, ast.Name) and imports.get(func.value.id) == "pytest")):
                continue
            name = node.name
            if isinstance(decorator, ast.Call):
                alias = next((kw.value for kw in decorator.keywords if kw.arg == "name"), None)
                if alias is not None:
                    name = alias.value if isinstance(alias, ast.Constant) and isinstance(alias.value, str) else None
            yield name, node, decorator


def _match_excerpt(lines, start, end, number, position):
    width = 160
    hit = lines[number - 1]
    column = min(max(0, position - 20), max(0, len(hit) - width))
    window = hit[column:column + width]
    left, right = number, number
    remaining = (end - start + 1) * width - len(window)
    while left > start and len(lines[left - 2]) <= remaining:
        left -= 1
        remaining -= len(lines[left - 1])
    while right < end and len(lines[right]) <= remaining:
        remaining -= len(lines[right])
        right += 1
    result = {
        "start_line": left, "match_excerpt_start_column": column + 1,
        "lines": [*lines[left - 1:number - 1], window, *lines[number:right]],
    }
    if len(window) < len(hit):
        result["match_line_chars"] = len(hit)
    if omitted := left - start + end - right:
        result["omitted_context_lines"] = omitted
    return result


def _citation(kind, path, lines, first, last):
    return {"kind": kind, "path": path.as_posix(), "start_line": first, "end_line": last,
            **block_lines(lines, first, last, max_lines=3, width=160)}


class FindBaseExamplesTool(ToolDefinition[FindBaseExamples, Feedback]):
    @classmethod
    def create(cls, conv_state, base, preferred=None):
        if preferred is not None:
            return [cls(description="Find old tests calling a Python symbol and cite the invocation, imports and "
                                    "fixture definitions. Docs and text mode search literally. Treat old assertions "
                                    "as setup evidence; use the issue for expected behavior.",
                        action_type=FindGroundedExamples, observation_type=Feedback,
                        executor=GroundedExamples(base, preferred))]
        return [cls(description="Search old tests or documentation at the PR's base commit for concrete API usage "
                                "and expectations. Returns up to four cited excerpts. Refine the literal or path "
                                "if the search hits a limit. Check the issue before adopting an old expectation.",
                    action_type=FindBaseExamples, observation_type=Feedback, executor=BaseExamples(base))]
