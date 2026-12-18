"""Contracts for legacy imports, physical packages and source fingerprints."""
import ast
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import evalium
from evalium._layout import MOVED
from evalium.generation.prompts import prompt_manifest
from evalium.generation.prompts.rendering import writer_tool_digest

ROOT = Path(evalium.__file__).resolve().parent


def test_historical_names_share_module_state():
    for old, new in MOVED.items():
        legacy = import_module("evalium." + old)
        implementation = import_module("evalium." + new)
        assert legacy is implementation, old
        assert Path(implementation.__file__).resolve() == ROOT / (new.replace(".", "/") + ".py")
        parent, _, name = ("evalium." + old).rpartition(".")
        assert getattr(import_module(parent), name) is implementation


def test_internal_imports_do_not_depend_on_compatibility_modules():
    for source in ROOT.rglob("*.py"):
        if "_compat" in source.parts:
            continue
        package = source.relative_to(ROOT).parent.parts
        for node in ast.walk(ast.parse(source.read_bytes())):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            prefix = package[:len(package) + 1 - node.level]
            modules = [node.module] if node.module else [ref.name for ref in node.names]
            for module in modules:
                assert ".".join((*prefix, module)) not in MOVED, (source, node.lineno)


def test_writer_imports_without_study_or_independent_panel():
    import subprocess
    import sys

    # Use a clean interpreter: earlier tests can already have loaded the panel.
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from evalium import agent
from evalium.generation.rivals import hardening, contract_probe, review_probes, rival_validation
from evalium.generation.tools import routed_examples
for name in ('research', 'experiment', 'discrimination', 'leakage'):
    assert 'evalium.' + name not in sys.modules, name
""", str(ROOT.parent)], check=True)


def test_old_manifest_labels_digest_the_live_implementations():
    flags = ["draft_quality", "failure_repair", "iterative_repair", "phased_draft"]
    manifest = prompt_manifest("testing", "matched", writer_interventions=flags)
    pins = manifest["handoff_sha256"]
    for old, actual in (
        ("generation/handoff.py", "generation/pipeline/handoff.py"),
        ("generation/interventions.py", "config/writer.py"),
        ("generation/runtime.py", "generation/pipeline/runtime.py"),
        ("generation/model.py", "models/model.py"),
    ):
        assert pins[old] == sha256((ROOT / actual).read_bytes()).hexdigest()
    assert manifest["repair_loop_sha256"] == sha256((ROOT / "generation/repair/repair_loop.py").read_bytes()).hexdigest()


def test_writer_tool_digest_detects_edits_in_each_moved_source():
    digest = writer_tool_digest.__wrapped__
    expected = digest()
    read = Path.read_bytes
    for relative in ("models/request_policy.py", "generation/pipeline/runtime.py",
                     "generation/context/access_context.py", "generation/tools/submission.py"):
        def modified(path):
            return read(path) + (b"# changed" if path.resolve() == ROOT / relative else b"")

        with patch.object(Path, "read_bytes", modified):
            assert digest() != expected, relative


def test_shared_digest_is_independent_of_snapshot_loading():
    from evalium.artifacts import sha
    from evalium.repository import case

    assert case.sha is sha
    assert case.MANIFESTS == ROOT / "cases"
    assert sha(b"fixture") == sha256(b"fixture").hexdigest()


def test_cli_dispatch_covers_every_non_development_command():
    from evalium.cli import HANDLERS, build_parser

    commands = next(action for action in build_parser()._actions if action.dest == "command")
    assert set(commands.choices) == set(HANDLERS) | {"pilot", "pair", "replay"}
    assert all(callable(handler) for handler in HANDLERS.values())


def test_cli_preserves_report_bytes_and_exclusive_creation(tmp_path, capsys):
    import pytest
    from evalium.commands.output import emit_report

    report = {"value": 2}
    output = tmp_path / "report.json"
    assert emit_report(None, report) == emit_report(output, report) == 0
    assert capsys.readouterr().out == output.read_text() == '{\n  "value": 2\n}\n'
    with pytest.raises(FileExistsError):
        emit_report(output, {})
