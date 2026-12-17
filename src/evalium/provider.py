"""Model identities, credentials and catalog rates for supported gateways."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import dotenv_values
from pydantic import SecretStr

from .model_routes import ENDPOINT, GO, GO_ROUTE, ROUTER_ROUTE, native_metadata, route_for

LOCAL_KEYS = Path.home() / ".config/evalium/providers.env"
ITERATIONS_PER_TURN = 10
TURNS = 2
DEFAULT_REQUEST_TIMEOUT_SECONDS = 180


def normalize_effort(value):
    """Normalize an effort token: None/default = provider default (no override
    sent), none/off = no thinking, anything else is the model's own effort
    name, kept verbatim (vocabulary is per-model, e.g. ultra/xhigh/max)."""
    if value is None:
        return None
    token = str(value).strip()
    lowered = token.lower()
    if lowered == "default":
        return None
    if lowered in {"none", "off"}:
        return "none"
    if not token or any(ch.isspace() for ch in token):
        raise ValueError("effort must be default, none, or a single-token provider effort name")
    return token


def check_effort_supported(model, effort, supported, *, thinking_off_translation=False):
    """Validate effort against the model's catalog vocabulary when it publishes
    one; stay permissive (accept any token) when it does not."""
    if effort is None or (effort == "none" and thinking_off_translation):
        return
    if supported and effort not in supported:
        raise ValueError(f"Unsupported reasoning effort {effort!r} for {model}")


def resolve_effort(model, effort, reasoning, *, thinking_off_translation=False):
    """Resolve the opt-in low-reasoning policy before reserving or dispatching."""
    supported = reasoning.get("effort")
    if effort == "lowest_supported":
        if reasoning.get("supported", True) is True:
            if isinstance(supported, (list, tuple)) and all(isinstance(s, str) for s in supported):
                for level in ("minimal", "low"):
                    if level in supported:
                        return level
        raise ValueError(f"No verified minimal/low reasoning level for {model}; "
                         "choose an explicit effort or default")
    if effort and (reasoning.get("supported") is False or
                   (supported is not None and (not isinstance(supported, (list, tuple))
                                               or not all(isinstance(s, str) for s in supported)))):
        raise ValueError(f"Unsupported reasoning effort {effort!r} for {model}")
    check_effort_supported(model, effort, supported, thinking_off_translation=thinking_off_translation)
    return effort


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _catalog_rows(request):
    opener = build_opener(NoRedirect())
    # Catalog reads are idempotent. Generation requests have their own dispatch ledger.
    for attempt in range(2):
        try:
            with opener.open(request, timeout=25) as response:
                return json.load(response)["data"]
        except HTTPError as exc:
            if attempt or exc.code not in {502, 503, 504}:
                raise
        except (TimeoutError, URLError) as exc:
            if attempt or isinstance(exc, URLError) and not isinstance(exc.reason, (TimeoutError, ConnectionError)):
                raise
        sleep(0.25)


def _reasoning_overrides(value):
    message = "EVALIUM_REASONING_BY_MODEL must be a JSON object mapping model IDs to effort strings or null"
    try:
        overrides = json.loads(value or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(message) from exc
    if not isinstance(overrides, dict) or any(value is not None and not isinstance(value, str)
                                              for value in overrides.values()):
        raise ValueError(message)
    return overrides


def credential(name: str, secrets: Path | None = None):
    if secrets is not None:
        key = dotenv_values(secrets, interpolate=False).get(name)
    else:
        key = os.getenv(name) or dotenv_values(LOCAL_KEYS, interpolate=False).get(name)
    if not key:
        raise ValueError(f"Set {name} or provide a secrets file")
    return key


def go_rates(item):
    cost = item.get("cost", {})
    text = cost.get("text", {})
    rates = {"unit": "token"}
    for field, bucket in (("prompt", "input"), ("completion", "output")):
        if "price" in text.get(bucket, {}):
            rates[field] = text[bucket]["price"] / 1_000_000
    for source, field in (("read", "input_cache_read"), ("write", "input_cache_write")):
        cache = text.get("input", {}).get("cache", {})
        if source in cache:
            rates[field] = cache[source] / 1_000_000
    rates["reservation_multiplier"] = math.prod(max(1, x["factor"]) for x in cost.get("multipliers", []))
    return rates


@dataclass(frozen=True)
class Provider:
    model: str
    key: SecretStr
    pricing: dict

    endpoint: str = ENDPOINT
    api_mode: str = "chat"
    input_cap: int | None = None
    output_cap: int | None = None
    catalog_input: int | None = None
    catalog_output: int | None = None
    # effort None means "default": no override is sent, the model decides.
    # effort "none" means no thinking. Levels are provider effort names.
    effort: str | None = None
    writer_thinking: str = "default"
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS
    single_tool_choice: str | None = None
    supports_low_effort: bool = False
    compact_at_percent: int = 85

    def __post_init__(self):
        for name in ("catalog_input", "catalog_output", "input_cap", "output_cap"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"Invalid {name} for {self.model}")
        if type(self.compact_at_percent) is not int or not 1 <= self.compact_at_percent <= 100:
            raise ValueError("compact_at_percent must be an integer from 1 to 100")
        if self.single_tool_choice not in {None, "auto"}:
            raise ValueError("single_tool_choice may only override a named tool with auto")
        if type(self.request_timeout_seconds) is not int or self.request_timeout_seconds < 1:
            raise ValueError("request_timeout_seconds must be a positive integer")
        if self.writer_thinking not in {"default", "disabled"}:
            raise ValueError("writer_thinking must be default or disabled")
        object.__setattr__(self, "effort", normalize_effort(self.effort))
        if (self.effort == "none" and self.writer_thinking == "default"
                and self.model == "opencode-go/deepseek-v4.1-flash" and self.api_mode == "chat"
                and self.endpoint == f"{GO}/openai/v1"):
            object.__setattr__(self, "writer_thinking", "disabled")
        if self.writer_thinking == "disabled":
            if (self.model != "opencode-go/deepseek-v4.1-flash" or self.api_mode != "chat"
                    or self.endpoint != f"{GO}/openai/v1"):
                raise ValueError("Disabling writer thinking requires the OpenCode Go DeepSeek V4.1 Flash chat endpoint")
            if self.effort not in {None, "none"}:
                raise ValueError("Disabled writer thinking conflicts with the requested reasoning effort")

    @property
    def input_estimator(self):
        if self.input_cap is None:
            return "off"
        if self.api_mode == "chat":
            return "chat"
        # Never relax the existing estimate on a metered or unknown route.
        if (self.endpoint == f"{GO}/openai/v1"
                and self.token_rate("prompt") == self.token_rate("completion") == 0
                and self.reserved_dispatch_cost_usd(1) == 0):
            return "responses"
        return "legacy_responses"

    def runtime_settings(self):
        return {"input_cap": self.input_cap, "output_cap": self.output_cap, "reasoning_effort": self.effort,
                "writer_thinking": self.writer_thinking, "transport_policy": 6,
                "catalog_input": self.catalog_input, "catalog_output": self.catalog_output,
                "compact_at_percent": self.compact_at_percent,
                "input_estimator": self.input_estimator,
                **({"single_tool_choice": self.single_tool_choice} if self.single_tool_choice else {}),
                "request_timeout_seconds": self.request_timeout_seconds}


    @property
    def wire_model(self):
        return self.model.removeprefix(route_for(self.model).prefix)

    def token_rate(self, name: str) -> float | None:
        value = self.pricing.get(name)
        if self.pricing.get("unit") != "token" or value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"Invalid per-token rate for {name}")
        rate = float(value)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid per-token rate for {name}")
        return rate

    def reserved_cost_usd(self, sessions: int) -> float:
        return self.reserved_dispatch_cost_usd(sessions * TURNS * ITERATIONS_PER_TURN)

    def reserved_dispatch_cost_usd(self, calls: int) -> float:
        prompt = self.token_rate("prompt")
        completion = self.token_rate("completion")
        if prompt is None or completion is None:
            raise ValueError("The model catalog does not provide per-token rates")
        # A cache write can cost more than an ordinary input token.
        max_input_rate = max(prompt, self.token_rate("input_cache_write") or 0,
                             self.token_rate("input_cache_read") or 0)
        max_input = self.input_cap or self.catalog_input
        max_output = self.output_cap or self.catalog_output
        if (max_input_rate and not max_input) or (completion and not max_output):
            raise ValueError("The catalog has no token ceiling for this budget reservation. Configure an explicit token cap.")
        per_call = (max_input or 0) * max_input_rate + (max_output or 0) * completion
        return calls * (per_call * self.pricing.get("reservation_multiplier", 1) + (self.token_rate("request") or 0))

    @classmethod
    def load(cls, model: str, secrets: Path | None, *, writer_settings: dict | None = None):
        route = route_for(model)
        key = credential(route.key, secrets)
        settings = None
        if writer_settings is None:
            settings = {**dotenv_values(secrets or LOCAL_KEYS, interpolate=False), **os.environ}
            overrides = _reasoning_overrides(settings.get("EVALIUM_REASONING_BY_MODEL"))
        wire_id = model.removeprefix(route.prefix)
        if route.catalog is None:
            item = native_metadata(wire_id, route)
        else:
            headers = {"User-Agent": "evalium-openhands/0.1"}
            if route != GO_ROUTE:
                headers["Authorization"] = f"Bearer {key}"
            req = Request(route.catalog, headers=headers)
            models = _catalog_rows(req)
            item = next((row for row in models if row["id"] == wire_id), None)
            if not item:
                raise ValueError(f"Model missing from selected catalog: {model}")
        limits = item.get("limit") or {}
        context = limits.get("context") or item.get("context_length")
        capacities = [c for c in (limits.get("input"), context) if c is not None]
        if any(type(c) is not int or c <= 0 for c in capacities):
            raise ValueError(f"Invalid input capacity for {model}")
        catalog_input = min(capacities, default=None)
        catalog_output = limits.get("output")
        if catalog_output is None:
            catalog_output = (item.get("top_provider") or {}).get("max_completion_tokens")
        if catalog_output is None:
            catalog_output = context
        if catalog_output is not None and (type(catalog_output) is not int or catalog_output <= 0):
            raise ValueError(f"Invalid output capacity for {model}")
        if settings is not None:
            def optional_cap(key):
                value = settings.get(key)
                if not value or value.lower() == "none":
                    return None
                number = int(value)
                if number < 1:
                    raise ValueError(f"{key} must be positive or none")
                return number

            # Old study shells often export these globally. Never silently
            # truncate a new run because of a previous reproduction session.
            replay = settings.get("EVALIUM_REPLAY_TOKEN_CAPS") == "1"
            input_cap = optional_cap("EVALIUM_MAX_INPUT_TOKENS") if replay else None
            output_cap = optional_cap("EVALIUM_MAX_OUTPUT_TOKENS") if replay else None
            compact_at = int(settings.get("EVALIUM_COMPACT_AT_PERCENT", "85"))
            effort = normalize_effort(overrides.get(model, settings.get("EVALIUM_REASONING_EFFORT")) or None)
            thinking = "default"
        else:
            keys = set(writer_settings)
            if not keys <= {"input_cap", "output_cap", "writer_thinking", "effort",
                            "request_timeout_seconds", "single_tool_choice", "compact_at_percent"}:
                raise ValueError("Unknown pinned writer setting")
            compact_at = writer_settings.get("compact_at_percent", 85)

            def pinned_cap(name, catalog_cap):
                value = writer_settings.get(name, "catalog")
                if value == "catalog":
                    return None
                if type(value) is not int or value < 1 or (catalog_cap is not None and value > catalog_cap):
                    raise ValueError(f"Invalid pinned {name} for {model}: {value!r} (catalog maximum {catalog_cap!r})")
                return value

            input_cap = pinned_cap("input_cap", catalog_input)
            output_cap = pinned_cap("output_cap", catalog_output)
            # Legacy writer_thinking="disabled" maps to effort="none".
            thinking = writer_settings.get("writer_thinking", "default")
            effort = normalize_effort(
                writer_settings.get("effort", "none" if thinking == "disabled" else "default"))
            if thinking == "disabled" and effort is None:
                effort = "none"
        reasoning = (item.get("capabilities") or {}).get("reasoning") or {}
        if not isinstance(reasoning, dict):
            reasoning = {}
        effort = resolve_effort(model, effort, reasoning, thinking_off_translation=(
            model == "opencode-go/deepseek-v4.1-flash" and item.get("recommended_api") == "chat-completions"))
        supported = reasoning.get("effort")
        options = dict(compact_at_percent=compact_at,
                       supports_low_effort=reasoning.get("supported", True) is True
                       and isinstance(supported, (list, tuple)) and "low" in supported,
                       input_cap=input_cap, output_cap=output_cap, catalog_input=catalog_input,
                       catalog_output=catalog_output, effort=effort, writer_thinking=thinking)
        if writer_settings and "single_tool_choice" in writer_settings:
            options["single_tool_choice"] = writer_settings["single_tool_choice"]
        if writer_settings and "request_timeout_seconds" in writer_settings:
            options["request_timeout_seconds"] = writer_settings["request_timeout_seconds"]
        if route == GO_ROUTE:
            api = item.get("recommended_api")
            if api not in {"chat-completions", "responses"}:
                raise ValueError(f"Unsupported coding model protocol: {api}")
            provider = cls(model, SecretStr(key), go_rates(item), f"{GO}/openai/v1",
                           "responses" if api == "responses" else "chat", **options)
        else:
            pricing = item.get("pricing") or {}
            if route == ROUTER_ROUTE:
                pricing = {**pricing, "unit": "token"}
                if effort and "supported_parameters" in item and "reasoning" not in item["supported_parameters"]:
                    raise ValueError(f"Router catalog does not advertise reasoning for {model}")
            provider = cls(model, SecretStr(key), pricing, route.endpoint, route.mode, **options)
        # A pilot can run without published rates, but malformed prices must
        # surface before the first paid request, including in the pilot path.
        for name in ("prompt", "completion", "input_cache_read", "input_cache_write", "request"):
            provider.token_rate(name)
        return provider
