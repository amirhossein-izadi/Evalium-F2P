"""Pinned OpenHands model transport, token budgeting and stage usage ledger."""
import json
from hashlib import sha256
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getfile
from pathlib import Path
from threading import Lock
from uuid import uuid4

from litellm import token_counter
from openhands.sdk import LLM, Agent
from openhands.sdk.tool import ToolExecutor
from pydantic import PrivateAttr

from ..cohort import mark_generation_dispatch
from ..model_routes import ANTHROPIC, GO
from ..observability import span
from ..observability.journal import update_active
from ..provider import ITERATIONS_PER_TURN, TURNS
from .request_policy import (
    DispatchLimitError,
    apply_chat_reasoning,
    chat_purpose,
    chat_telemetry,
    restrict_chat_tools,
)
from .usage import record_response_usage, save_model_usage, save_usage

__all__ = ["BudgetedAgent", "BudgetedLLM", "DispatchLimitError", "model_call",
           "record_response_usage", "save_model_usage", "save_usage"]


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

    evalium_native_single_call: bool = False
    evalium_single_submission: bool = False
    evalium_recover_submissions: bool = False
    evalium_catalog_id: str | None = None
    evalium_input_cap: int | None = None
    evalium_output_cap: int | None = None
    evalium_effort: str | None = None
    evalium_writer_thinking: str = "default"
    evalium_single_tool_choice: str | None = None
    input_rate: float | None = None
    output_rate: float | None = None
    request_fee: float = 0

    _no_provider_reasoning: bool = PrivateAttr(default=False)
    _handoff_limit: int | None = PrivateAttr(default=None)
    _rejected_plan_at: int | None = PrivateAttr(default=None)
    _validated_plan: dict | None = PrivateAttr(default=None)
    _post_plan_lookup: bool = PrivateAttr(default=False)
    _draft_lookup_calls: int | None = PrivateAttr(default=None)
    _submit_only: bool = PrivateAttr(default=False)
    _stable_tools: bool = PrivateAttr(default=False)
    _final_submission: bool = PrivateAttr(default=False)
    _submission_dispatch: int | None = PrivateAttr(default=None)
    _call_limit: int = PrivateAttr(default=TURNS * ITERATIONS_PER_TURN)
    _dispatches: list[int] = PrivateAttr(default_factory=list)
    _chat_dispatches: list[dict] = PrivateAttr(default_factory=list)
    _responses_dispatches: list[dict] = PrivateAttr(default_factory=list)
    _dispatch_lock: Lock = PrivateAttr(default_factory=Lock)
    _blocked_reason: str | None = PrivateAttr(default=None)

    _submission_recoveries: list[dict] = PrivateAttr(default_factory=list)

    def _writer_response(self, result, tools):
        if self._stable_tools:
            # The catalog is a declaration, never permission. Check the entire
            # batch before returning a single action to the SDK for execution.
            active = {t.name for t in tools}
            calls = result.message.tool_calls or ()
            if (any(c.name not in active for c in calls)
                    or (self._post_plan_lookup and len(calls) > 1
                        and any(c.name != "submit_test" for c in calls))):
                raise DispatchLimitError("inactive_phase_tool")
        if self._submit_only and (self._validated_plan is not None or self._rejected_plan_at is not None):
            if any(call.name != "submit_test" for call in result.message.tool_calls or ()):
                raise DispatchLimitError("invalid_writing_tool")
        if self._handoff_limit is not None:
            calls = result.message.tool_calls or []
            allowed = {t.name for t in tools}
            if (any(c.name not in allowed for c in calls)
                    or len(calls) > 1 and any(c.name in {"ready_to_write_test", "finish_investigation"} for c in calls)):
                raise DispatchLimitError("invalid_investigation_tool_batch")
            return result
        if self.evalium_recover_submissions and any(t.name == "submit_test" for t in tools or ()):
            from .submission_recovery import limit_submissions, recover_single_description, recover_submission

            message, record = recover_submission(result.message)
            if record is None:
                message, record = recover_single_description(message)
            if self.evalium_single_submission and record is None:
                message, record = limit_submissions(message)
            if record is not None:
                self._submission_recoveries.append({"dispatch": len(self._dispatches), **record})
                return result.model_copy(update={"message": message})
        return result

    def _tool_views(self, messages, tools):
        from .handoff import BOUNDARIES, LOOKUPS, phase_tools

        active = phase_tools(tools, self)
        if not self._stable_tools:
            return messages, active, active
        visible = LOOKUPS | BOUNDARIES | {"submit_test"}
        catalog = [t for t in tools or () if t.name in visible]
        names = {t.name for t in catalog}
        if len(names & BOUNDARIES) != 1 or "submit_test" not in names:
            raise DispatchLimitError("invalid_phase_catalog")
        if self._requires_submission():
            active = [t for t in active if t.name == "submit_test"]
        last_plan = self._handoff_limit is not None and len(self._dispatches) + 1 == self._handoff_limit
        if last_plan or (self._post_plan_lookup and self._requires_submission()):
            from openhands.sdk.llm.message import Message, TextContent
            from .prompts.rendering import handoff_message

            text = handoff_message("retry_plan" if last_plan else "submit_now",
                                   boundary=next(iter(names & BOUNDARIES)))
            messages = [*messages, Message(role="user", content=[TextContent(text=text)])]
        return messages, catalog, active

    def generate(self, messages, tools=None, *args, **kwargs):
        messages, catalog, active = self._tool_views(messages, tools)
        result = super().generate(messages, catalog, *args, **kwargs)
        return self._writer_response(result, active)

    async def agenerate(self, messages, tools=None, *args, **kwargs):
        messages, catalog, active = self._tool_views(messages, tools)
        result = await super().agenerate(messages, catalog, *args, **kwargs)
        return self._writer_response(result, active)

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

    def _requires_submission(self):
        return self._submit_only or (
            self._draft_lookup_calls is not None and len(self._dispatches) >= self._draft_lookup_calls
        )

    def _last_writer_call(self, request):
        # Reviewer dispatches have already consumed their share of the arm budget.
        return (
            self._final_submission and len(self._dispatches) + 1 == self._call_limit
            and any(t.get("function", t).get("name") == "submit_test" for t in request.get("tools") or ())
        )

    def _catalog_record(self, request):
        # Preserve declaration order. Hash the final SDK request, after filtering.
        schema = json.dumps(request.get("tools") or [], ensure_ascii=False, separators=(",", ":"))
        return {"tools_sha256": sha256(schema.encode()).hexdigest(), "stable_tools": self._stable_tools}

    def _build_responses_call_kwargs(self, *args, **kwargs):
        request = super()._build_responses_call_kwargs(*args, **kwargs)
        self._go_headers(request)
        final = self._last_writer_call(request)
        submit_only = (self._requires_submission() and not self._stable_tools) or final
        if submit_only:
            request["tools"] = [t for t in request.get("tools") or [] if t.get("name") == "submit_test"]
            if len(request["tools"]) != 1:
                raise DispatchLimitError("submission_tool_missing")
        effort = self.evalium_effort or ("none" if self._no_provider_reasoning else None)
        if effort:
            request["reasoning"] = {**(request.get("reasoning") or {}), "effort": effort}
        choice = request.get("tool_choice")
        named = choice.get("name") if isinstance(choice, dict) else None
        auto = self.evalium_single_tool_choice == "auto" and (submit_only or named)
        if auto and named and not submit_only:
            request["tools"] = [t for t in request.get("tools") or [] if t.get("name") == named]
            if len(request["tools"]) != 1:
                raise DispatchLimitError("named_tool_missing")
        if self.base_url == f"{GO}/openai/v1" or auto:
            request["tool_choice"] = "auto"
        elif submit_only:
            request["tool_choice"] = {"type": "function", "name": "submit_test"}
        if self.evalium_native_single_call and any(t.get("name") == "submit_test" for t in request.get("tools") or []):
            request["parallel_tool_calls"] = False
        content = json.dumps({k: request.get(k) for k in ("instructions", "input", "tools", "tool_choice")}, ensure_ascii=False)
        self._reserve([{"role": "user", "content": content}], None, None,
                      responses=self._catalog_record(request))
        if final:
            self._submission_dispatch = len(self._dispatches)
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
        purpose = chat_purpose(request)
        effort = self.evalium_effort or ("none" if self._no_provider_reasoning else None)
        apply_chat_reasoning(request, base_url=self.base_url, model=self.model, effort=effort,
                             no_provider_reasoning=self._no_provider_reasoning,
                             writer_thinking=self.evalium_writer_thinking)
        final = self._last_writer_call(request)
        submit_only = (self._requires_submission() and not self._stable_tools) or final
        restrict_chat_tools(request, base_url=self.base_url, model=self.model, submit_only=submit_only,
                            single_tool_choice=self.evalium_single_tool_choice)
        record = chat_telemetry(request, purpose)
        if request.get("tools"):
            record.update(self._catalog_record(request))
        if self.evalium_native_single_call and purpose == "writer":
            request["parallel_tool_calls"] = False
            record["parallel_tool_calls"] = False
        self._reserve(request["messages"], request.get("tools"), request.get("tool_choice"), chat=record)
        request["max_retries"] = 0
        if final:
            self._submission_dispatch = len(self._dispatches)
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

    def _reserve(self, messages, tools, choice, *, chat=None, responses=None):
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
                except Exception:  # noqa: BLE001 - unsupported tokenizers make the estimate unavailable
                    estimate = 0
                if self.evalium_input_cap is not None and estimate <= 0:
                    self._blocked_reason = "input_count_unavailable"
                elif self.evalium_input_cap is not None and estimate > self.evalium_input_cap:
                    self._blocked_reason = "estimated_input_limit"
            if self._blocked_reason:
                raise DispatchLimitError(self._blocked_reason)
            mark_generation_dispatch()
            self._dispatches.append(estimate)
            if responses is not None:
                self._responses_dispatches.append({"dispatch": len(self._dispatches), **responses})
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
