"""Focused checks for source scope, execution evidence and OpenHands schemas."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from litellm import ModelResponse
from pydantic import SecretStr

from evalium.generation.runtime import create_conversation, run_turn
from evalium.generation.tools.base_examples import FindGroundedExamples, GroundedExamples
from evalium.generation.tools.diagnostics import diagnostic
from evalium.generation.tools.entry_points import EntryPoints, FindEntryPoints
from evalium.generation.tools.source import InspectSource, InspectSourceReader
from evalium.generation.tools.symbols import SymbolIndex
from evalium.generation.writer_context import draft_context
from evalium.provider import Provider


class GroundedWriterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base, self.head = self.root / "base", self.root / "head"
        self.write(self.base, "pkg/__init__.py", "from .api import Client as PublicClient\n")
        self.write(self.base, "pkg/api.py", "class Client:\n    def send(self, item):\n        return item\n")
        self.write(self.base, "pkg/entry.py",
                   "from .api import Client\n\ndef relay(client, item):\n    return drive(client, item)\n"
                   "\ndef drive(client, item):\n    return Client.send(client, item)\n")
        self.write(self.head, "pkg/api.py", "class Client:\n    def send(self, item):\n        return NEW_VALUE\n")
        self.write(self.head, "pkg/private.py", "def unrelated():\n    return HIDDEN\n")
        self.write(self.head, "tests/test_added.py", "def test_hidden():\n    return HIDDEN_TEST\n")
        self.write(self.base, "tests/test_api.py",
                   "from pkg.api import Client as C\n\ndef test_send(fixture):\n"
                   "    item = fixture\n    assert C().send(item)\n")
        self.write(self.base, "tests/conftest.py", "import pytest\n\n@pytest.fixture\ndef fixture():\n    return 1\n")
        self.changed = {"pkg/api.py": {3}}
        self.allowed = ["pkg/api.py", "tests/test_added.py"]

    @staticmethod
    def write(root, relative, source):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)

    def test_qualified_and_reexported_symbols_obey_snapshot_scope(self):
        reader = InspectSourceReader(self.base, self.head, self.allowed, self.changed)
        result = json.loads(reader(InspectSource(symbol="pkg.PublicClient.send")).payload)
        self.assertEqual(result["matches"][0]["signature"], "Client.send(self, item)")
        self.assertNotIn("NEW_VALUE", str(result))
        after = reader(InspectSource(symbol="pkg.api.Client.send", revision="head")).payload
        self.assertIn("NEW_VALUE", after)
        for name in ("pkg/private.py", "tests/test_added.py", "../head/pkg/api.py"):
            self.assertIn("outside", reader(InspectSource(path=name, revision="head")).payload)
        (self.base / "pkg" / "leak.py").symlink_to(self.head / "pkg" / "private.py")
        self.assertNotIn("HIDDEN", reader(InspectSource(path="pkg/leak.py")).payload)
        self.assertEqual(json.loads(reader(InspectSource(symbol="pkg.leak.unrelated")).payload)["matches"], [])

    def test_class_lookup_returns_constructor_and_decorated_member_signatures(self):
        self.write(self.base, "pkg/api.py",
                   "class Client(Parent):\n    category = 'base'\n"
                   "    def __init__(self, config):\n"
                   + "".join(f"        self.field_{i} = config\n" for i in range(15))
                   + "    @property\n    def key(self) -> str:\n        return unrelated_work()\n")
        reader = InspectSourceReader(self.base, self.head, self.allowed, self.changed, class_summaries=True)
        result = json.loads(reader(InspectSource(symbol="pkg.api.Client")).payload)["matches"][0]
        self.assertIn("class Client(Parent):", result["source"])
        self.assertIn("self.field_14 = config", result["source"])
        self.assertIn("@property\n    def key(self) -> str:", result["source"])
        self.assertNotIn("unrelated_work", result["source"])
        self.assertNotIn("NEW_VALUE", result["source"])
        self.assertFalse(result["source_truncated"])
        legacy = InspectSourceReader(self.base, self.head, self.allowed, self.changed)
        header = json.loads(legacy(InspectSource(symbol="pkg.api.Client")).payload)["matches"][0]
        self.assertEqual(header["source"], "class Client(Parent):")
        self.assertEqual(header["end_line"], result["end_line"])
        self.assertTrue(header["source_truncated"])
        self.assertEqual(header["next_start"], 2)

    def test_class_summary_points_to_an_unrepresented_nested_class(self):
        self.write(self.base, "pkg/api.py", "class Client:\n    class Setup:\n        key = 1\n")
        index = SymbolIndex(self.base, self.head, self.allowed, class_summaries=True)
        result = index.lookup("pkg.api.Client")["matches"][0]
        self.assertEqual(result["source"], "class Client:\n    ...")
        self.assertTrue(result["source_truncated"])
        self.assertEqual(result["next_start"], 2)

    def test_class_lookup_reports_omitted_members_under_utf8_byte_budget(self):
        self.write(self.base, "pkg/api.py", "class Client:\n    def __init__(self):\n"
                   "        self.large = '" + "λ" * 4000 + "'\n"
                   "    def send(self, item):\n        return item\n")
        index = SymbolIndex(self.base, self.head, self.allowed, class_summaries=True)
        result = index.lookup("pkg.api.Client")["matches"][0]
        self.assertLessEqual(len(result["source"].encode()), 6000)
        self.assertTrue(result["source_truncated"])
        self.assertEqual(result["next_start"], 2)
        self.assertIn("def send(self, item):", result["source"])

    def test_call_examples_cite_import_invocation_and_local_input(self):
        search = GroundedExamples(self.base, self.changed)
        result = json.loads(search(FindGroundedExamples(query="pkg.api.Client.send", corpus="tests")).payload)
        self.assertEqual(result["matches"][0]["match"], "import_binding")
        self.assertEqual(result["matches"][0]["invocation"], "C().send(item)")
        self.assertEqual([item["kind"] for item in result["matches"][0]["base_setup"]], ["import", "fixture"])
        self.assertEqual(result["matches"][0]["local_setup"][0]["lines"], ["    item = fixture"])
        evidence = draft_context(self.base, "The send(item) behavior changes.",
                                 "@@ -1 +1 @@ def send(self, item):",
                                 self.changed, head=self.head, access_mode="grounded")
        self.assertEqual(evidence["status"], "found")
        self.assertEqual(evidence["access"]["mode"], "grounded")
        self.assertNotIn("NEW_VALUE", str(evidence))

    def test_call_example_retains_a_prefix_of_a_multiline_fixture(self):
        self.write(self.base, "tests/conftest.py", "import pytest\n\n@pytest.fixture\ndef fixture():\n"
                   "    first = 1\n    second = 2\n    third = 3\n    return first + second + third\n")
        search = GroundedExamples(self.base, self.changed)
        result = json.loads(search(FindGroundedExamples(query="pkg.api.Client.send", corpus="tests")).payload)
        fixture = next(item for item in result["matches"][0]["base_setup"] if item["kind"] == "fixture")
        self.assertEqual(fixture["lines"], ["@pytest.fixture", "def fixture():", "    first = 1"])
        self.assertEqual(fixture["next_start"], 6)
        self.assertEqual(fixture["omitted_lines"], 3)

    def test_follow_citation_to_old_test_and_resolve_assigned_receiver(self):
        self.write(self.base, "tests/test_api.py",
                   "from pkg.api import Client as C\n\ndef test_send():\n"
                   "    client = C()\n    client.send(1)\n")
        result = json.loads(GroundedExamples(self.base, self.changed)(
            FindGroundedExamples(query="Client.send", corpus="tests")
        ).payload)
        match = result["matches"][0]
        self.assertEqual(match["symbol"], "pkg.api.Client.send")
        self.assertEqual(match["match"], "import_binding")
        self.assertEqual(match["local_setup"][0]["line"], 4)
        reader = InspectSourceReader(self.base, self.head, self.allowed, self.changed)
        self.assertIn("client.send(1)", reader(InspectSource(path=match["path"])).payload)
        self.assertIn("outside", reader(InspectSource(path="tests/test_added.py", revision="head")).payload)

    def test_nested_package_lookup_uses_base_markers_and_preserves_scope(self):
        path = "packages/component/code/feature/client.py"
        self.write(self.base, "packages/component/code/feature/__init__.py", "")
        self.write(self.base, path, "class Client:\n    def send(self): return 1\n")
        self.write(self.head, path, "class Client:\n    def send(self): return 2\n")
        self.write(self.head, "packages/component/code/feature/hidden.py", "def secret(): pass")
        index = SymbolIndex(self.base, self.head, [path])
        for options in ({}, {"path": path}, {"revision": "head"}):
            result = index.lookup("feature.client.Client.send", **options)
            self.assertEqual([item["path"] for item in result["matches"]], [path])
        self.assertFalse(index.lookup("other.client.Client.send", path=path)["matches"])
        self.assertFalse(index.lookup("feature.hidden.secret", revision="head")["matches"])
        self.assertFalse(index.lookup("client.Client.send", path=path)["matches"])

    def test_duplicate_import_roots_surface_ambiguity(self):
        paths = []
        for prefix in ("one", "two"):
            self.write(self.base, prefix + "/unit/__init__.py", "")
            paths.append(prefix + "/unit/tasks.py")
            self.write(self.base, paths[-1], "def run(): pass")
        index = SymbolIndex(self.base, self.head, paths)
        result = index.lookup("unit.tasks.run")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual([item["path"] for item in result["matches"]], paths)

    def test_lookup_recovers_cross_module_routes(self):
        tool = EntryPoints(self.base, self.changed)
        result = json.loads(tool(FindEntryPoints(path="pkg/api.py", symbol="Client.send")).payload)
        self.assertEqual(result["status"], "found")
        self.assertIn(["relay", "drive"], [[step["symbol"] for step in route] for route in result["routes"]])

    def test_diagnostic_exposes_symbols_but_not_observed_values(self):
        index = SymbolIndex(self.base, self.head, self.allowed, self.changed)
        obs = {"status": "error", "revision": "head", "test_line": 12,
               "exception": "NameError", "detail": "SECRET_TEXT\nNameError: name 'Client' is not defined",
               "production_frames": [{"path": "pkg/api.py", "line": 3, "function": "send"},
                                     {"path": "tests/test_added.py", "line": 2, "function": "test_hidden"}]}
        result = diagnostic(obs, index)
        self.assertEqual(result["base_definitions"]["matches"][0]["path"], "pkg/api.py")
        self.assertEqual([frame["path"] for frame in result["source_frames"]], ["pkg/api.py"])
        self.assertNotIn("SECRET_TEXT", str(result))

    def test_openhands_dispatches_new_schema_and_receives_observation(self):
        case = SimpleNamespace(base=self.base, head=self.head,
                               instance=SimpleNamespace(context=self.allowed))
        sandbox = SimpleNamespace(case=case, changed=self.changed)
        out = self.root / "conversation"
        out.mkdir()
        provider = Provider("gpt-4o-mini", SecretStr("fixture"), {})
        requests = []

        def respond(**request):
            requests.append(request)
            name, args = ("read_source", {"symbol": "pkg.api.Client.send"}) if len(requests) == 1 else (
                "finish", {"message": "Read completed."}
            )
            message = {"role": "assistant", "tool_calls": [{
                "id": f"call-{len(requests)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}
            return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}])

        with closing(create_conversation(sandbox, provider, out, None, grounded_tools=True)) as conversation:
            with patch("openhands.sdk.llm.llm.litellm_acompletion", side_effect=respond):
                conversation.send_message("Find the signature.")
                run_turn(conversation)
        schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in requests[0]["tools"]}
        self.assertIn("find_entry_points", schemas)
        self.assertIn("symbol", schemas["read_source"]["properties"])
        self.assertIn("Client.send(self, item)", str(requests[1]["messages"]))


def test_explicit_old_test_helpers_never_grant_head_access(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    path = "package/testing/utils.py"
    for root in base, head:
        (root / path).parent.mkdir(parents=True)
        (root / path).write_text(f"class Helper:\n    def setup(self): return '{root.name}'\n")
    index = SymbolIndex(base, head, [path])
    assert index.lookup("package.testing.utils.Helper.setup")["matches"][0]["line"] == 2
    assert index.lookup("Helper", path=path)["status"] == "found"
    assert index.lookup("Helper", path=path, revision="head")["status"] == "path_outside_source_scope"
    assert not index.lookup("package.testing.utils.Helper", revision="head")["matches"]
    assert not index.lookup("Helper", path="../head/" + path)["matches"]
    (base / "package/testing/leak.py").symlink_to(head / path)
    assert not index.lookup("package.testing.leak.Helper")["matches"]


def test_import_and_inherited_hints_are_not_declarations(tmp_path):
    (tmp_path / "api.py").write_text(
        "from other import format as show\n"
        "class Root:\n    def render(self): pass\n"
        "class Parent(Root): pass\nclass Child(Parent): pass\n"
        "class Ambiguous(Root, Other): pass\nclass Cycle(Cycle): pass\n"
    )
    index = SymbolIndex(tmp_path, tmp_path, ["api.py"])
    alias = index.lookup("show", path="api.py")
    assert alias["status"] == "not_found"
    assert alias["definition_hints"][0]["try_symbol"] == "other.format"
    result = index.lookup("api.Child.render")
    assert not result["matches"]
    assert result["definition_hints"] == [{"kind": "possible_inherited_method", "path": "api.py",
                                           "line": 3, "try_symbol": "Root.render"}]
    for name in ("Ambiguous.render", "Cycle.render", "Child.missing"):
        assert "definition_hints" not in index.lookup(name, path="api.py")
