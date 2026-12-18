"""Expose the bounded base call graph as read-only writer evidence."""

import json
from functools import cached_property
from pathlib import Path

from openhands.sdk import Action, ToolDefinition
from openhands.sdk.tool import ToolExecutor
from pydantic import Field

from ..context.access_context import signature
from ..context.access_routes import base_paths, entry_routes, reverse_calls
from .feedback import Feedback
from .symbols import production_path


class FindEntryPoints(Action):
    path: str = Field(max_length=500, description="Base Python path containing the focal definition")
    symbol: str = Field(max_length=180, description="Local definition, for example Class.method")


class EntryPoints(ToolExecutor):
    def __init__(self, base, preferred):
        self.base = Path(base).resolve()
        self.preferred = {Path(path) for path in preferred if production_path(Path(path))}

    @cached_property
    def graph(self):
        return reverse_calls(self.base, base_paths(self.base, self.preferred)) if self.preferred else ({}, {}, 0)

    def __call__(self, action: FindEntryPoints, conversation=None):
        relative = Path(action.path)
        nodes, edges, parsed = self.graph
        owner, _, name = action.symbol.rpartition(".")
        focal = (relative, owner or None, name)
        routes = [
            [{**signature(key[1], nodes[key]), "path": key[0].as_posix(), "call_line": line}
             for key, line in route]
            for route in entry_routes(focal, edges)
        ] if focal in nodes else []
        status = "found" if routes else ("no_static_route" if focal in nodes else "definition_not_indexed")
        return Feedback(payload=json.dumps({"revision": "base", "status": status,
                                            "modules_parsed": parsed, "routes": routes}))


class FindEntryPointsTool(ToolDefinition[FindEntryPoints, Feedback]):
    @classmethod
    def create(cls, conv_state, base, preferred):
        return [cls(description="Find possible public call chains to a local definition in old production source. "
                                "Routes are static hints assembled from resolvable calls. Inspect the caller "
                                "or retrieve a base usage example before relying on a route.",
                    action_type=FindEntryPoints, observation_type=Feedback,
                    executor=EntryPoints(base, preferred))]
