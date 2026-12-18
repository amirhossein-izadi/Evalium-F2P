"""Select existing tests using only the production diff and the base revision."""
import ast
import re
import shlex
from itertools import islice
from pathlib import PurePosixPath

from ..environments.project_config import pytest_settings
from ..environments.swebench import require_swebench
from ..native_runner.recipes import COMMAND_FAMILIES, FUNCTION_RUNNERS, REPOSITORY_FAMILIES

TESTBED_PYTHON = "/opt/miniconda3/envs/testbed/bin/python"
IGNORE = {"py", "tests", "test", "src", "lib", "core", "init", "contrib", "django"}


def words(text):
    return set(re.findall(r"[a-z][a-z0-9]+", text.lower())) - IGNORE


def runner(row):
    require_swebench()
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS

    repo, revision = row["repo"], row["version"]
    recipe = MAP_REPO_VERSION_TO_SPECS.get(repo, {}).get(revision, {})
    raw = recipe.get("test_cmd")
    if not isinstance(raw, str):
        raise ValueError(f"No supported test command for {repo} {revision} in the pinned SWE-bench recipe")
    command = shlex.split(raw)
    env = {}
    while command and re.fullmatch(r"[A-Z_]+=.*", command[0]):
        key, value = command.pop(0).split("=", 1)
        env[key] = value
    if command and re.fullmatch(r"python(?:3(?:\.\d+)?)?", PurePosixPath(command[0]).name):
        if command[1:2] == ["-m"] and len(command) > 2 and command[2] in {"pytest", "tox"}:
            command = command[2:]
        elif len(command) > 1 and PurePosixPath(command[1]).name == "runtests.py":
            command = command[1:]
    entry = PurePosixPath(command[0]).name if command else "<empty>"
    family = COMMAND_FAMILIES.get(entry) or REPOSITORY_FAMILIES.get((repo, entry))
    if family is None or any(token in {"&&", "||", "|", ";", ">", "<", ">>"} for token in command):
        raise ValueError(f"Unsupported test runner {entry!r} for {repo} {revision}; no panel adapter for this recipe")
    return family, command, env


def rank_files(row, paths):
    roots = re.findall(r"^(?:--- a/|\+\+\+ b/)(.+)$", row["patch"], re.M)
    focal = set().union(*(words(path) for path in roots))
    stems = {token for p in roots for token in words(PurePosixPath(p).stem)}
    issue = words(row["problem_statement"][:1800])
    def rank(path):
        tokens = words(path)
        score = 8 * len(words(PurePosixPath(path).stem) & stems) + 4 * len(tokens & focal)
        return -score, -len(tokens & issue), path.count("/"), path

    tests = []
    for path in paths:
        p = PurePosixPath(path)
        if p.suffix != ".py" or not (p.name.startswith("test_") or p.name in {"test.py", "tests.py"} or p.name.endswith("_test.py")):
            continue
        if set(p.parts) & {"fixtures", "testdata", "test_data", "input", "examples", "build", ".git"}:
            continue
        if row["repo"] == "django/django" and p.parts[0] != "tests":
            continue
        tests.append(path)
    return sorted(tests, key=rank)


def selectors(path, source, row):
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    targets = []
    focus = words(row["patch"]) | words(row["problem_statement"][:1200])
    lines = source.splitlines()
    for top in module.body:
        owner = top.name if isinstance(top, ast.ClassDef) else None
        for item in top.body if owner else [top]:
            if not isinstance(item, ast.FunctionDef) or not item.name.startswith("test_"):
                continue
            if owner and not (owner.startswith("Test") or owner.endswith(("Test", "Tests", "TestCase"))
                              or any("TestCase" in ast.unparse(base) for base in top.bases)):
                continue
            target = "::".join(x for x in (path, owner, item.name) if x)
            # Avoid expensive external services and test parametrizations in the small P2P panel.
            body = "\n".join(lines[item.lineno - 1:item.end_lineno])
            external = any(marker in body for marker in ("httpbin(", "subprocess.", "pytest.mark.network"))
            targets.append((external, -len(words(item.name) & focus), len(body), target))
    return [target for *_, target in sorted(targets)]


def retarget(panel, target):
    """Reuse a trusted native runner recipe with a different base test selector."""
    path, *names = target.split("::")
    if (not names or not all(n.isidentifier() for n in names)
            or not re.fullmatch(r"[\w/.-]+\.py", path) or path.startswith(("/", "-"))
            or any(p.startswith(".") for p in path.split("/"))):
        raise ValueError("Invalid trace selector")
    option = {**panel, "target": target}
    if "pytest" in panel:
        return {**option, "pytest": [target]}
    if "django_selectors" in panel and path.startswith("tests/"):
        label = ".".join([path.removeprefix("tests/")[:-3].replace("/", "."), *names])
        return {**option, "django_selectors": {target: label}, "command": [*panel["command"][:-1], label]}
    if panel.get("family") in FUNCTION_RUNNERS and panel["command"][-2] == "-k":
        return {**option, "command": [*panel["command"][:-3], path, "-k", names[-1]]}
    return None


def _unique_keywords(targets):
    """Exclude ambiguous substring filters from native file-runner proposals."""
    names = [t.split("::")[-1] for t in targets]
    for i, target in enumerate(targets):
        if target.count("::") == 1 and not any(names[i] in n for j, n in enumerate(names) if i != j):
            yield target


def _panel_files(row, paths):
    """Prefer exact package-local tests in diff order, then use lexical rank.

    Token overlap alone overweights long paths in multi-package patches.
    Keep the independent writer retrieval ranking unchanged.
    """
    exact = {}
    for path in re.findall(r"^\+\+\+ b/(.+\.py)$", row["patch"], re.M):
        module = PurePosixPath(path)
        for name in (f"test_{module.name}", f"{module.stem}_test.py"):
            for folder in (module.parent / "tests", module.parent):
                exact.setdefault(str(folder / name), len(exact))
    return sorted(rank_files(row, paths), key=lambda p: exact.get(p, len(exact)))


def proposals(row, base, limit=5):
    paths = (p.relative_to(base).as_posix() for p in base.rglob("*.py") if p.is_file() and not p.is_symlink())
    family, command, env = runner(row)
    if family == "pytest":
        options, env = pytest_settings(base, command[1:], env)
    panel = []
    alternates = []
    for path in _panel_files(row, paths)[:30]:
        try:
            source = (base / path).read_text()
        except UnicodeError:
            continue
        candidates = selectors(path, source, row)
        if family in FUNCTION_RUNNERS:
            # Native -k filters match substrings. Never credit a passing sibling
            # for a skipped or missing test, or inadvertently run a second case.
            candidates = _unique_keywords(candidates)
        for index, target in enumerate(islice(candidates, 2)):
            parts = target.split("::")
            if family == "pytest":
                value = {"pytest": [target], "options": options}
            elif family == "django":
                label = ".".join([path.removeprefix("tests/")[:-3].replace("/", "."), *parts[1:]])
                value = {"command": [TESTBED_PYTHON, *command, label], "family": family,
                         "django_selectors": {target: label}}
            elif family in FUNCTION_RUNNERS:
                value = {"command": [TESTBED_PYTHON, *command, path, "-k", parts[-1]], "family": family}
            else:
                value = {"command": [TESTBED_PYTHON, "-m", *command, target], "family": family}
            # A broken import or an incompatible fixture often affects a whole
            # file. Try distinct ranked files before taking a second test per file.
            (alternates if index else panel).append({"target": target, "env": env, **value})
            if len(panel) == limit:
                return panel
    return (panel + alternates)[:limit]
