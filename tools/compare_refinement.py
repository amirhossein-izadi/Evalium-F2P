"""Characterize prompt selection, source pins and actual feedback sent to forked writers."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock, patch

import evalium
from evalium.generation.interventions import WriterIntervention
from evalium.generation.prompts import prompt_manifest
from evalium.generation.refinement import RefinementSettings, SharedDraft, refine_arm

try:
    from evalium._layout import implementation_path
except ModuleNotFoundError as error:
    if error.name != "evalium._layout":
        raise

    def implementation_path(name):
        return name


def manifests():
    options = get_args(WriterIntervention)
    cases = [(), *((name,) for name in options), options, tuple(reversed(options))]
    for protocol in ("legacy", "matched", "probe", "repair_probe", "contract", "historical", "hardening"):
        for flags in cases:
            try:
                record = prompt_manifest("testing", protocol, True, draft_access_context="grounded_v3",
                                         writer_interventions=flags, semantic_judge=True, forecast=True)
            except KeyError as exc:
                yield [protocol, flags, "KeyError", str(exc)]
                continue
            # Preserve key order and verify the bytes of every source pin against
            # its own checkout, then compare the manifest independent of revision.
            root = Path(evalium.__file__).resolve().parent
            from hashlib import sha256
            for key, value in record.items():
                if not key.endswith("_sha256") or key in {"asset_sha256", "writer_tool_sha256"}:
                    continue
                if isinstance(value, dict):
                    for name, digest in value.items():
                        if not any(p.is_file() and sha256(p.read_bytes()).hexdigest() == digest
                                   for p in (root / implementation_path(name),
                                             root / implementation_path("generation/" + name))):
                            raise ValueError((key, name))
                    record[key] = list(value)
                else:
                    record[key] = "source"
            # This group is additive; it was absent at 8210cad.
            record.pop("pipeline_sha256", None)
            yield [protocol, flags, record]


def revisions():
    targets = {"lines": {"targets": [3]}, "branches": {"targets": [[3, 4]]}}
    attempt = {"artifact": "candidate-1.py", "behavioral_candidate": True, "sha256": "fixture"}
    for arm in ("baseline", "guided", "guided_refresh", "guided_assertions", "repair"):
        for flags in ([], ["final_submission", "deduplicate_submissions", "single_submission",
                           "recover_submissions", "native_single_call"]):
            draft = SharedDraft(attempt, "candidate-1.py", b"test source", targets,
                                {"writer_interventions": flags}, {"usage": "fixture"}, [])
            source = Mock()
            branch = source.fork.return_value
            branch.id.hex = "fixture"
            writer = branch.agent.llm
            writer._dispatches = []
            settings = RefinementSettings("matched", "condition", 4, False, None, "structured", adaptive_writer=True)
            with TemporaryDirectory() as tmp, patch("evalium.generation.refinement.run_turn"), \
                    patch("evalium.generation.refinement.save_usage") as save:
                out = Path(tmp) / arm
                refine_arm(source, SimpleNamespace(), None, out, arm, draft, settings)
                save.assert_called_once_with(branch, None, out)
                branch.close.assert_called_once()
                protocol = json.loads((out / "protocol.json").read_bytes())
                branch.send_message.assert_called_once_with(protocol["revision_prompt"])
                yield [protocol, writer._call_limit, writer.evalium_native_single_call,
                       writer.evalium_single_submission, writer.evalium_recover_submissions]


if __name__ == "__main__":
    print(evalium.__file__)
    output = {"manifests": list(manifests()), "revisions": list(revisions())}
    Path(sys.argv[1]).write_text(json.dumps(output, indent=1) + "\n")
