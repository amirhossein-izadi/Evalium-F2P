"""Pinned OpenHands model transport, token budgeting and stage usage ledger."""
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getfile
from pathlib import Path
from threading import Lock
from uuid import uuid4
import json

from litellm import token_counter
from openhands.sdk import Agent, LLM
from openhands.sdk.tool import ToolExecutor
from pydantic import PrivateAttr

from ..observability import span
from ..observability.journal import update_active
from ..model_routes import ANTHROPIC, ENDPOINT, GO, ROUTER
from ..provider import ITERATIONS_PER_TURN, TURNS
from ..results import write_json


class DispatchLimitError(ValueError):
    """Local limit stopped the request before the model transport."""


def record_response_usage(fields, response, input_rate=None, output_rate=None, request_fee=0):
    chat = fields.get("chat_dispatch")
    if chat is not None:
        choices = getattr(response, "choices", None)
        if choices:
            choice = choices[0]
            chat["finish_reason"] = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            if message is not None:
                chat["returned_tools"] = [call.function.name for call in (getattr(message, "tool_calls", None) or [])]
    usage = getattr(response, "usage", None)
    # LiteLLM may normalize an empty usage object to zero counters. A chat
    # exchange here always has a prompt. Preserve unavailable measurements.
    if usage is None or not (getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0)):
        return
    prompt = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None) or getattr(usage, "output_tokens_details", None)
    for key, source, name in (("input_tokens", usage, "prompt_tokens"), ("output_tokens", usage, "completion_tokens"),
                              ("input_tokens", usage, "input_tokens"), ("output_tokens", usage, "output_tokens"),
                              ("cache_read_tokens", prompt, "cached_tokens"),
                              ("cache_write_tokens", usage, "cache_creation_input_tokens"),
                              ("cache_write_tokens", prompt, "cache_write_tokens"),
                              ("reasoning_tokens", completion, "reasoning_tokens")):
        value = getattr(source, name, None)
        if type(value) is int and value >= 0:
            fields[key] = value
    if chat is not None:
        chat["completion_tokens"] = fields.get("output_tokens")
        chat["reasoning_tokens"] = fields.get("reasoning_tokens")
    if input_rate is not None and output_rate is not None and "output_tokens" in fields:
        fields["estimated_input_usd"] = fields["input_tokens"] * input_rate
        fields["estimated_output_usd"] = fields["output_tokens"] * output_rate
        fields["estimated_cost_usd"] = fields["estimated_input_usd"] + fields["estimated_output_usd"] + request_fee


_attempt = ContextVar("evalium_dispatch", default=None)


@contextmanager
def model_call(model, catalog_id):
    with span("llm.call", model=catalog_id or model.removeprefix("openai/"), dispatched=False) as fields:
        token = _attempt.set(fields)
        try:
            yield fields
        except DispatchLimitError as exc:
            fields["block_reason"] = str(exc)
            raise
        finally:
            _attempt.reset(token)


class BudgetedLLM(LLM):
    """Meter the final chat request, including tool schemas, on the pinned SDK."""

    evalium_catalog_id: str | None = None
    evalium_input_cap: int | None = None
    evalium_output_cap: int | None = None
    evalium_effort: str | None = None
    evalium_writer_thinking: str = "default"
    input_rate: float | None = None
    output_rate: float | None = None
    request_fee: float = 0

    _no_provider_reasoning: bool = PrivateAttr(default=False)
    _submit_only: bool = PrivateAttr(default=False)
    _call_limit: int = PrivateAttr(default=TURNS * ITERATIONS_PER_TURN)
    _dispatches: list[int] = PrivateAttr(default_factory=list)
    _chat_dispatches: list[dict] = PrivateAttr(default_factory=list)
    _dispatch_lock: Lock = PrivateAttr(default_factory=Lock)
    _blocked_reason: str | None = PrivateAttr(default=None)

    def _transport_call(self, **kwargs):
        with model_call(self.model, self.evalium_catalog_id) as fields:
            response = super()._transport_call(**kwargs)
            record_response_usage(fields, response, self.input_rate, self.output_rate, self.request_fee)
            return response

    async def _atransport_call(self, **kwargs):
        with model_call(self.model, self.evalium_catalog_id) as fields:
            response = await super()._atransport_call(**kwargs)
            record_response_usage(fields, response, self.input_rate, self.output_rate, self.request_fee)
            return response

    def responses(self, *args, **kwargs):
        with model_call(self.model, self.evalium_catalog_id) as fields:
            result = super().responses(*args, **kwargs)
            record_response_usage(fields, result.raw_response, self.input_rate, self.output_rate, self.request_fee)
            return result

    async def aresponses(self, *args, **kwargs):
        with model_call(self.model, self.evalium_catalog_id) as fields:
            result = await super().aresponses(*args, **kwargs)
            record_response_usage(fields, result.raw_response, self.input_rate, self.output_rate, self.request_fee)
            return result

    _go_session_id: str = PrivateAttr(default_factory=lambda: uuid4().hex)

    def _go_headers(self, request):
        if self.base_url == f"{GO}/openai/v1":
            request["extra_headers"] = {
                **(request.get("extra_headers") or {}),
                "User-Agent": "evalium-openhands/0.1",
                "x-opencode-session": self._go_session_id,
            }

    def _build_responses_call_kwargs(self, *args, **kwargs):
        request = super()._build_responses_call_kwargs(*args, **kwargs)
        self._go_headers(request)
        if self._submit_only:
            request["tools"] = [t for t in request.get("tools") or [] if t.get("name") == "submit_test"]
            if not request["tools"]:
                raise DispatchLimitError("submission_tool_missing")
        effort = self.evalium_effort or ("none" if self._no_provider_reasoning else None)
        if effort:
            request["reasoning"] = {**(request.get("reasoning") or {}), "effort": effort}
        if self.base_url == f"{GO}/openai/v1":
            request["tool_choice"] = "auto"
        elif self._submit_only:
            request["tool_choice"] = {"type": "function", "name": "submit_test"}
        content = json.dumps({k: request.get(k) for k in ("instructions", "input", "tools", "tool_choice")}, ensure_ascii=False)
        self._reserve([{"role": "user", "content": content}], None, None)
        if self.evalium_output_cap is None:
            request.pop("max_output_tokens", None)
        else:
            request["max_output_tokens"] = self.evalium_output_cap
        request["max_retries"] = 0
        return request

    def _prepare_transport_kwargs(self, **kwargs):
        # OpenHands 1.66 calls this for each sync and async chat transport attempt.
        request = super()._prepare_transport_kwargs(**kwargs)
        self._go_headers(request)
        names = {t.get("function", {}).get("name") for t in request.get("tools") or []}
        if "submit_test" in names:
            purpose = "writer"
        elif len(names) == 1 and names <= {"record_review", "record_probe", "record_contract"}:
            purpose = "reviewer"
        else:
            purpose = "other"
        deepseek_go = self.base_url == f"{GO}/openai/v1" and self.model == "openai/deepseek-v4.1-flash"
        effort = self.evalium_effort or ("none" if self._no_provider_reasoning else None)
        request.pop("thinking", None)
        request.pop("reasoning_effort", None)
        if self.base_url in {ENDPOINT, ROUTER} and self.model.startswith("openai/openai/"):
            # Both the SDK and LiteLLM strip a transport prefix; the second one
            # belongs to the gateway's catalog ID and must be sent on the wire.
            request["model"] = self.model
        if self.base_url == ANTHROPIC and effort:
            request["drop_params"] = False
        if deepseek_go and (effort == "none" or self.evalium_writer_thinking == "disabled"):
            request.pop("reasoning_effort", None)
            request["extra_body"] = {**(request.get("extra_body") or {}), "thinking": {"type": "disabled"}}
        elif effort and (self.base_url == ROUTER or self.base_url == ENDPOINT and self._no_provider_reasoning):
            body = {**(request.get("extra_body") or {}), "reasoning": {"effort": effort}}
            if self.base_url == ROUTER:
                body["provider"] = {**body.get("provider", {}), "require_parameters": True}
            request["extra_body"] = body
        elif effort:
            # LiteLLM translates this to native Anthropic parameters for the selected model.
            request["reasoning_effort"] = effort
        if self._submit_only:
            allowed = [tool for tool in request.get("tools") or [] if tool["function"]["name"] == "submit_test"]
            if len(allowed) != 1:
                raise DispatchLimitError("submission_tool_missing")
            request.update(tools=allowed, tool_choice={"type": "function", "function": {"name": "submit_test"}})
        claude = self.base_url == ANTHROPIC or self.base_url == ROUTER and self.model.startswith("openai/anthropic/")
        if claude and isinstance(request.get("tool_choice"), dict):
            # Thinking Claude models require auto. Expose only the requested tool.
            target = request["tool_choice"].get("function", {}).get("name")
            if target:
                request["tools"] = [t for t in request["tools"] if t["function"]["name"] == target]
                request["tool_choice"] = "auto"
        thinking = (request.get("extra_body") or {}).get("thinking") or {}
        record = {"purpose": purpose, "thinking": thinking.get("type", "default"),
                  "reasoning_effort": ((request.get("extra_body") or {}).get("reasoning") or {}).get("effort", request.get("reasoning_effort")), "finish_reason": None, "returned_tools": None,
                  "completion_tokens": None, "reasoning_tokens": None}
        self._reserve(request["messages"], request.get("tools"), request.get("tool_choice"), chat=record)
        request["max_retries"] = 0
        # LiteLLM translates explicit completion limits for native Messages.
        request.pop("max_tokens", None)
        output_cap = self.evalium_output_cap
        if output_cap is None and self.base_url == ANTHROPIC:
            output_cap = self.max_output_tokens  # required by native Messages
        if output_cap is None:
            request.pop("max_completion_tokens", None)
        else:
            request["max_completion_tokens"] = output_cap
        return request

    def _reserve(self, messages, tools, choice, *, chat=None):
        with self._dispatch_lock:
            if self._blocked_reason:
                raise DispatchLimitError(self._blocked_reason)
            if len(self._dispatches) >= self._call_limit:
                self._blocked_reason = "dispatch_limit"
            else:
                try:
                    estimate = token_counter(model=self.model, messages=messages,
                                             tools=tools, tool_choice=choice,
                                             use_default_image_token_count=True)
                except Exception:
                    estimate = 0
                if self.evalium_input_cap is not None and estimate <= 0:
                    self._blocked_reason = "input_count_unavailable"
                elif self.evalium_input_cap is not None and estimate > self.evalium_input_cap:
                    self._blocked_reason = "estimated_input_limit"
            if self._blocked_reason:
                raise DispatchLimitError(self._blocked_reason)
            self._dispatches.append(estimate)
            attempt = _attempt.get()
            if chat is not None:
                self._chat_dispatches.append(chat)
                if attempt is not None:
                    attempt["chat_dispatch"] = chat
            if attempt is not None:
                attempt.update(dispatched=True, estimated_input_tokens=estimate)
                update_active(dispatched=True, estimated_input_tokens=estimate)


class BudgetedAgent(Agent):
    # LocalConversation.fork revalidates the agent from its serialized fields.
    # Typing the adapter here preserves the checks and starts a fresh ledger.
    llm: BudgetedLLM
    _candidate_reviewer: ToolExecutor | None = PrivateAttr(default=None)
    _sdk_turns: list[dict] = PrivateAttr(default_factory=list)

    @property
    def prompt_dir(self) -> str:
        # Retain the bundled Agent prompt preset across this local subclass.
        return str(Path(getfile(Agent)).with_name("prompts"))


def save_usage(conversation, provider, output):
    save_model_usage(conversation.agent.llm, provider, output, conversation.agent._sdk_turns)


def save_model_usage(llm, provider, output, sdk_turns):
    usage = llm.metrics.token_usages
    totals = {name: sum(getattr(row, name) for row in usage) for name in
              ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    complete = len(usage) == len(llm._dispatches)
    prompt, completion = provider.token_rate("prompt"), provider.token_rate("completion")
    reported_estimate = adjusted = None
    if prompt is not None and completion is not None:
        request_fees = len(usage) * (provider.token_rate("request") or 0)
        reported_estimate = totals["prompt_tokens"] * prompt + totals["completion_tokens"] * completion + request_fees
        read, write = provider.token_rate("input_cache_read"), provider.token_rate("input_cache_write")
        # On this chat endpoint cached tokens are buckets within input, and
        # reasoning tokens a subset of completion. Never bill either twice.
        if (all(row.cache_read_tokens + row.cache_write_tokens <= row.prompt_tokens for row in usage)
                and (not totals["cache_read_tokens"] or read is not None)
                and (not totals["cache_write_tokens"] or write is not None)):
            ordinary = totals["prompt_tokens"] - totals["cache_read_tokens"] - totals["cache_write_tokens"]
            adjusted = (ordinary * prompt + totals["completion_tokens"] * completion
                        + totals["cache_read_tokens"] * (read or 0) + totals["cache_write_tokens"] * (write or 0) + request_fees)
    write_json(output / "usage.json", {
        "model": provider.model, "catalog_pricing": provider.pricing,
        "sdk_turns": sdk_turns,
        "writer_thinking": provider.writer_thinking,
        "chat_dispatches": getattr(llm, "_chat_dispatches", []),
        "calls": [row.model_dump(mode="json") for row in usage],
        "reported_token_totals": totals, "usage_complete": complete,
        "dispatch_limit": llm._call_limit, "dispatch_count": len(llm._dispatches),
        "input_token_estimates": list(llm._dispatches), "blocked_reason": llm._blocked_reason,
        "input_token_limit_per_call": provider.input_cap, "output_token_limit_per_call": provider.output_cap,
        "reasoning_effort": provider.effort,
        "reported_subtotal_usd_without_cache_discount": reported_estimate,
        "estimated_cost_usd_without_cache_discount": reported_estimate if complete else None,
        "estimated_cost_usd_with_cache_rates": adjusted if complete else None,
    })
