"""Versioned prompt assets for the generator and its paired interventions."""

import json
import tomllib
from functools import cache
from hashlib import sha256
from importlib.resources import files
from string import Template
from typing import Literal

from ..._layout import implementation_path
from .catalog import DRAFT_ACCESS_ASSETS, asset_names
from .provenance import implementation_manifest

PromptProfile = Literal["core", "testing"]


@cache
def _assets(name: str) -> bytes:
    return files(__package__).joinpath(name).read_bytes()


@cache
def _templates() -> dict[str, Template]:
    messages = tomllib.loads(_assets("messages.toml").decode())
    return {key: Template(value) for key, value in messages.items()}


def render(name: str, **values: object) -> str:
    return _templates()[name].substitute(values)


def handoff_message(name, **values):
    return Template(tomllib.loads(_assets("handoff.toml").decode())[name]).substitute(values)


def writer_policy_guidance(manifest):
    assets = (manifest or {}).get("asset_sha256", {})
    return [_assets(name).decode().strip() for name in ("single_submission.md", "public_surface.md")
            if name in assets]


def exploration_guidance(calls):
    return Template(_assets("explore_draft.md").decode().strip()).substitute(calls=calls)


def testing_guidance() -> str:
    return _assets("testing.md").decode().strip()


def draft_route_guidance(*, contracts=False) -> str:
    text = _assets("draft_route.md").decode().strip()
    if contracts:
        text += "\n" + _assets("api_contracts.md").decode().strip()
    return text


def failure_repair_guidance(evidence, *, mechanical=False):
    guide = tomllib.loads(_assets("failure_repair.toml").decode())
    hint = guide[evidence["kind"]]
    if evidence.get("missing"):
        hint = f"Unresolved dependency {evidence['missing']!r}. {hint}"
    prefix = "The harness added import unittest before screening again.\n" if mechanical else ""
    return f"{prefix}{shared_repair_guidance()}\n{hint}"


def shared_repair_guidance() -> str:
    return _assets("shared_repair.md").decode().strip()


def scenario_extension_guidance():
    return _assets("scenario_extension.md").decode().strip()


def final_submission_guidance(remaining: int) -> str:
    return Template(_assets("final_submission.md").decode().strip()).substitute(remaining=remaining)


def deduplication_guidance():
    return _assets("deduplicate_submissions.md").decode().strip()


def reference_repair_guidance():
    return _assets("repair_reference.md").decode().strip()


def hardening_v2_guidance():
    return _assets("hardening_v2.md").decode().strip()


def isolated_guidance() -> str:
    return _assets("isolated_assertions.md").decode().strip()


def hardening_guidance() -> str:
    return _assets("hardening.md").decode().strip()


def writer_triage_guidance(kind: str) -> str:
    return _writer_triage()[kind]


@cache
def _writer_triage() -> dict[str, str]:
    return tomllib.loads(_assets("writer_triage.toml").decode())


def secondary_scenario_guidance() -> str:
    return _assets("writer_secondary_scenario.md").decode().strip()


def draft_usage_guidance(evidence: dict) -> str:
    access = evidence.get("access")
    asset = "draft_usage.md"
    if access is not None:
        asset = DRAFT_ACCESS_ASSETS[access.get("mode", True)]
    return _assets(asset).decode().strip() + "\n" + json.dumps(evidence, ensure_ascii=False)


@cache
def writer_tool_digest() -> str:
    """Pin the tool registry, conditional registration and implementation sources."""
    generation = files("evalium.generation")
    # Retain the logical names in the digest for both old and packaged sources.
    modules = ("access_context.py", "runtime.py", "request_policy.py")
    if generation.joinpath("pipeline").is_dir():
        root = files("evalium")
        resources = {name: root.joinpath(implementation_path("generation/" + name)) for name in modules}
    else:
        resources = {name: generation.joinpath(name) for name in modules}
    resources["issue_text.py"] = files("evalium.environments").joinpath("issue_text.py")
    resources.update({f"tools/{tool.name}": tool for tool in generation.joinpath("tools").iterdir()
                      if tool.is_file() and tool.name.endswith(".py")})
    digest = sha256()
    for name, resource in sorted(resources.items()):
        digest.update(name.encode() + b"\0" + sha256(resource.read_bytes()).digest())
    return digest.hexdigest()


def prompt_manifest(profile: PromptProfile, refinement_protocol="legacy", judge=False, *,
                    draft_access_context=False, writer_interventions=(), semantic_judge=False, forecast=False) -> dict:
    names = asset_names(profile, refinement_protocol, judge, draft_access_context,
                        writer_interventions, semantic_judge, forecast)
    return {
        "profile": profile,
        "asset_sha256": {name: sha256(_assets(name)).hexdigest() for name in names},
        "writer_tool_sha256": writer_tool_digest(),
        **implementation_manifest(refinement_protocol, writer_interventions, semantic_judge),
    }


def focused_refinement_context(**values):
    return Template(_assets("focused_refinement.md").decode()).substitute(values)


def check_test_guidance():
    return _assets("check_test.md").decode().strip()


def annotated_coverage_guidance(excerpt):
    return Template(_assets("coverage_context.md").decode()).substitute(excerpt=excerpt).strip()


def assertion_guidance():
    return _assets("strengthen_assertions.md").decode().strip()


def refinement(arm: str, lines, arcs, predicates, examples) -> str:
    parts = [render("revision")]
    if arcs:
        parts.append(render("branch_feedback", points=json.dumps(arcs)))
    if lines:
        parts.append(render("line_feedback", points=json.dumps(lines)))
    if arm == "contrast":
        parts.append(render("contrast", predicates=json.dumps(predicates)))
        if examples:
            parts.append(render("disagreement", examples=json.dumps(examples)))
    return "\n".join(parts)
