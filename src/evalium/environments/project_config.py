"""Read only base checkout metadata needed for isolated builds and tests."""

import ast
import configparser
from fnmatch import fnmatchcase
import re
import shlex
import tomllib
from pathlib import PurePosixPath


def _read(root, name):
    file = root / name
    if not file.is_file() or file.is_symlink() or file.stat().st_size > 1024 * 1024:
        return ""
    try:
        return file.read_text(encoding="utf-8")
    except UnicodeError:
        return ""


def _project(root):
    try:
        return tomllib.loads(_read(root, "pyproject.toml"))
    except tomllib.TOMLDecodeError:
        return {}


def _get(mapping, *path):
    for name in path:
        if not isinstance(mapping, dict):
            return None
        mapping = mapping.get(name)
    return mapping


def discovered_sibling(root, package, path):
    """Require a common, explicit package discovery root. Never run setup.py."""
    parent = PurePosixPath(package).parent
    if parent.as_posix() not in {"lib", "src"} or not path.is_relative_to(parent):
        return False
    names = path.parent.relative_to(parent).parts
    if not names or not all(n.isidentifier() for n in names):
        return False
    try:
        tree = ast.parse(_read(root, "setup.py"))
    except (SyntaxError, ValueError, RecursionError):
        return False
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "setup"]
    if len(calls) != 1:
        return False
    fields = {kw.arg: kw.value for kw in calls[0].keywords}
    discovery = fields.get("packages")
    if not isinstance(discovery, ast.Call) or not isinstance(discovery.func, ast.Name):
        return False
    finder = discovery.func.id
    if finder not in {"find_packages", "find_namespace_packages"}:
        return False
    try:
        options = {kw.arg: ast.literal_eval(kw.value) for kw in discovery.keywords}
        if len(discovery.args) == 1 and "where" not in options:
            options["where"] = ast.literal_eval(discovery.args[0])
        elif discovery.args:
            return False
        if (ast.literal_eval(fields["package_dir"]) != {"": str(parent)}
                or options.pop("where", None) != str(parent) or options.keys() - {"include", "exclude"}):
            return False
    except (KeyError, ValueError, TypeError, RecursionError):
        return False
    for patterns in options.values():
        if not isinstance(patterns, (list, tuple)) or not all(isinstance(p, str) for p in patterns):
            return False
    for i in range(1, len(names) + 1):
        if finder == "find_packages" and not (root / parent.joinpath(*names[:i]) / "__init__.py").is_file():
            return False
        if any(fnmatchcase(".".join(names[:i]), p) for p in options.get("exclude", ())):
            return False
    return any(fnmatchcase(".".join(names), p) for p in options.get("include", ("*",)))


def native_package(root):
    """Opt in only for a declared SCM version file and actual Cython sources."""
    project = _project(root)
    requires = _get(project, "build-system", "requires")
    if not isinstance(requires, list) or not any(
            isinstance(r, str) and re.match(r"(?i)^cython(?:[<>=!~; \[]|$)", r) for r in requires):
        return None
    scm = _get(project, "tool", "setuptools_scm")
    name = _get(scm, "version_file") or _get(scm, "write_to")
    if not isinstance(name, str) or not re.fullmatch(r"(?:(?:src|lib)/)?[A-Za-z_]\w*/_version\.py", name):
        return None
    package = PurePosixPath(name).parent
    directory = root / package
    if directory.resolve() != root.resolve() / package or not directory.is_dir():
        return None
    if any(p.is_file() and not p.is_symlink() for p in directory.rglob("*.pyx")):
        return package.as_posix()
    return None


def _addopts(root):
    for file, section in (("pytest.ini", "pytest"), (".pytest.ini", "pytest"),
                          ("pyproject.toml", None), ("tox.ini", "pytest"), ("setup.cfg", "tool:pytest")):
        if section is None:
            settings = _get(_project(root), "tool", "pytest", "ini_options")
            if isinstance(settings, dict):
                return settings.get("addopts", "")
            continue
        config = configparser.ConfigParser(interpolation=None, strict=False)
        config.read_string(_read(root, file))
        if config.has_section(section) or (file.endswith("pytest.ini") and (root / file).is_file()):
            return config.get(section, "addopts", fallback="")
    return ""


def _project_plugin(root):
    # Only the project's own pytest companion declared as a test dependency.
    # Use its conventional pytest11 entry name, never a module from arbitrary config.
    config = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        config.read_string(_read(root, "setup.cfg"))
    except configparser.Error:
        return None
    name = config.get("metadata", "name", fallback="").strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        return None
    requirements = config.get("options", "tests_require", fallback="").lower().splitlines()
    if any(r.strip() in {"pytest-" + name, "pytest_" + name} for r in requirements):
        return "pytest_" + name
    return None


def pytest_settings(root, options, env):
    """Keep plugin autoload off. Never copy arbitrary addopts to the command."""
    try:
        raw = _addopts(root)
        flags = shlex.split(raw) if isinstance(raw, str) else []
    except (configparser.Error, ValueError):
        flags = []
    plugin = "pytest_doctestplus.plugin"
    if "--doctest-rst" in flags + options:
        if plugin not in flags + options:
            options = ["-p", plugin, *options]
        env = {"HYPOTHESIS_STORAGE_DIRECTORY": "/tmp/hypothesis", **env}
    companion = _project_plugin(root)
    if companion and companion not in flags + options and "no:" + companion not in flags + options:
        options = ["-p", companion, *options]
    return options, env
