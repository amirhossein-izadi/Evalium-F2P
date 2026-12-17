"""OpenHands rolling summaries on the current fork's own model and ledger."""
from contextlib import contextmanager
from contextvars import ContextVar

from openhands.sdk.context.condenser import (
    CondenserBase,
    LLMSummarizingCondenser,
    NoCondensationAvailableException,
)
from openhands.sdk.llm.exceptions import LLMNoResponseError, LLMServiceUnavailableError, LLMTimeoutError

summarizing = ContextVar("evalium_summarizing", default=False)


class StageCondenser(CondenserBase):
    """Bind at step time: a serialized condenser LLM would bypass fork budgets."""

    def handles_condensation_requests(self):
        return True

    @contextmanager
    def _summary(self, view, agent_llm):
        if agent_llm is None:
            yield None
            return
        forced = view.unhandled_condensation_request
        # Leave the last slot for an action. Never replace the original task
        # with a hard reset if there is no complete range to summarize.
        limit = agent_llm._handoff_limit or agent_llm._call_limit
        if len(agent_llm._dispatches) + 1 >= limit or len(view) <= 2:
            if forced:
                raise NoCondensationAvailableException("No room for a summary and another action")
            yield None
            return
        sdk = LLMSummarizingCondenser(llm=agent_llm, max_tokens=agent_llm.compact_at_tokens)
        if not sdk.condensation_requirement(view, agent_llm):
            yield None
            return
        before = len(agent_llm._dispatches)
        token = summarizing.set(True)
        try:
            yield sdk
        except NoCondensationAvailableException as exc:
            # SDK wraps transport failures. Never treat a paid failed summary
            # as if there was no suitable history to compress.
            if len(agent_llm._dispatches) > before:
                rows = agent_llm._chat_dispatches or agent_llm._responses_dispatches
                rows[-1]["summary_status"] = "failed"
            if isinstance(exc.__cause__, (LLMTimeoutError, LLMServiceUnavailableError)):
                raise exc.__cause__ from None
            if forced or (exc.__cause__ is not None and not isinstance(exc.__cause__, LLMNoResponseError)):
                raise
        finally:
            summarizing.reset(token)

    def _checked(self, result, llm):
        if not result.summary or not result.summary.strip():
            raise NoCondensationAvailableException("Empty summary")
        rows = llm._chat_dispatches or llm._responses_dispatches
        rows[-1]["condensation_id"] = result.id
        rows[-1]["summary_status"] = "applied"
        return result

    def condense(self, view, agent_llm=None):
        with self._summary(view, agent_llm) as sdk:
            if sdk is not None:
                return self._checked(sdk.get_condensation(view, agent_llm), agent_llm)
        return view

    async def acondense(self, view, agent_llm=None):
        with self._summary(view, agent_llm) as sdk:
            if sdk is not None:
                return self._checked(await sdk.aget_condensation(view, agent_llm), agent_llm)
        return view
