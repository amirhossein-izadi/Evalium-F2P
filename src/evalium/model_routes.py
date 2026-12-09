"""Explicit writer routes. Unqualified vendor/model IDs belong to Hormouz."""
from dataclasses import dataclass
from importlib.resources import files
import json

GO = "https://opencode.ai/inference/go"
ENDPOINT = "https://api.hormouz.net/v1"
ROUTER = "https://openrouter.ai/api/v1"
OPENAI = "https://api.openai.com/v1"
ANTHROPIC = "https://api.anthropic.com"


@dataclass(frozen=True)
class Route:
    prefix: str
    key: str
    endpoint: str
    catalog: str | None
    mode: str = "chat"


GO_ROUTE = Route("opencode-go/", "OPENCODE_API_KEY", GO + "/openai/v1", GO + "/v1/models")
ROUTER_ROUTE = Route("openrouter/", "OPENROUTER_API_KEY", ROUTER, ROUTER + "/models")
OPENAI_ROUTE = Route("direct/openai/", "OPENAI_API_KEY", OPENAI, None, "responses")
CLAUDE_ROUTE = Route("direct/anthropic/", "ANTHROPIC_API_KEY", ANTHROPIC, None)
HORMOUZ_ROUTE = Route("", "HORMOUS_API_KEY", ENDPOINT, ENDPOINT + "/models")


def route_for(model):
    for route in (GO_ROUTE, ROUTER_ROUTE, OPENAI_ROUTE, CLAUDE_ROUTE):
        if model.startswith(route.prefix):
            if model == route.prefix:
                raise ValueError("Supply the upstream model ID after the provider prefix")
            return route
    if model.startswith("direct/"):
        raise ValueError("Unknown direct provider")
    return HORMOUZ_ROUTE


def native_metadata(model, route):
    # Use the pinned dependency's snapshot, independent of service credentials.
    path = files("litellm").joinpath("model_prices_and_context_window_backup.json")
    registry = json.loads(path.read_bytes())
    vendor = "anthropic" if route == CLAUDE_ROUTE else "openai"
    item = registry.get(f"{vendor}/{model}") or registry.get(model) or {}
    if item.get("litellm_provider") != vendor:
        item = {}
    pricing = {"unit": "token", "source": "bundled-litellm"}
    # Cost estimates are for standard, synchronous text requests. Reserve the
    # highest published long-context rate as well as the ordinary rate.
    multiplier = 1.0
    for source, target in (("input_cost_per_token", "prompt"), ("output_cost_per_token", "completion"),
                           ("cache_read_input_token_cost", "input_cache_read"),
                           ("cache_creation_input_token_cost", "input_cache_write")):
        if source in item:
            rate = item[source]
            pricing[target] = rate
            tier_rates = [v for k, v in item.items() if k.startswith(source + "_above_")]
            if tier_rates:
                if rate:
                    multiplier = max(multiplier, max(tier_rates) / rate)
                elif max(tier_rates):
                    pricing.pop(target)
    pricing["reservation_multiplier"] = multiplier
    return {"id": model, "pricing": pricing,
            "limit": {"input": item.get("max_input_tokens"), "output": item.get("max_output_tokens")}}
