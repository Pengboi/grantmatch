"""Opt-in six-role ADK flow: route, fan out, independently critique, prioritize."""

import json
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from contextvars import ContextVar
from time import perf_counter

from google.adk.agents import BaseAgent, LlmAgent, ParallelAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.genai import types

from . import handoff
from .agent import BriefWriter, navigator, pass_to_brief
from .evidence import build_cards
from .planner import parse
from .responses import answer_part
from .roles import ROLES

# ParallelAgent branches run in different tasks. Keep failures local to this invocation
# and out of model prompts, event payloads and session state.
_branch_errors: ContextVar[list[Exception]] = ContextVar("grantmatch_branch_errors")


def _defer_failure(
    callback_context: CallbackContext, llm_request: LlmRequest, error: Exception
) -> LlmResponse | None:
    errors = _branch_errors.get(None)
    if errors is None:
        return None
    errors.append(error)
    return LlmResponse(error_code="BRANCH_FAILURE")


SPECIALISTS = ("discovery", "eligibility", "strategy")
PRIOR = {"critique": SPECIALISTS, "report": (*SPECIALISTS, "critique")}


def needs_panel(result: dict) -> bool:
    return result["action"] in ("explore", "why", "what_if") and result["status"] in (
        "ok",
        "no_match",
    )


def _route(tool, args: dict, tool_context: ToolContext, tool_response: dict) -> None:
    pass_to_brief(tool, args, tool_context, tool_response)
    # Explicit commands, including follow-up amounts, remain free and deterministic.
    if needs_panel(tool_response) and parse(tool_context.user_content.parts[0].text) is None:
        tool_context.state["temp:cards"] = build_cards(tool_response)


def _prior(role: str, state) -> dict:
    # ADK branches share a session. Never read the output of a parallel sibling.
    return {key: state[f"temp:pick:{key}"] for key in PRIOR.get(role, ())}


def _prepare(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    role = callback_context.agent_name
    state = callback_context.state
    cards = state["temp:cards"]
    prior = _prior(role, state)
    body = handoff.payload(role, cards, prior, state["temp:screen"])
    body["topics"] = handoff.focus(callback_context.user_content.parts[0].text)
    llm_request.contents = [types.Content(role="user", parts=[types.Part(text=json.dumps(body))])]
    llm_request.config.response_mime_type = "application/json"
    llm_request.config.response_json_schema = handoff.schema(role, cards, prior)
    llm_request.config.automatic_function_calling = types.AutomaticFunctionCallingConfig(
        disable=True
    )
    state[f"temp:start:{role}"] = perf_counter()


def _accept(callback_context: CallbackContext, llm_response: LlmResponse) -> LlmResponse:
    role = callback_context.agent_name
    state = callback_context.state
    cards = state["temp:cards"]
    prior = _prior(role, state)
    if llm_response.partial:
        return LlmResponse(partial=True)
    part = answer_part(llm_response)
    selected = None
    if part and part.text:
        try:
            selected = handoff.validate(role, part.text, cards, prior)
        except ValueError:
            # A veto or malformed selection withholds the entire panel, never just one row.
            pass
    state[f"temp:pick:{role}"] = selected
    if role == "report" and selected:
        state["temp:panel"] = handoff.render_panel(cards, {**prior, role: selected})
    # Do not propagate arbitrary model text, actions or tool calls into history.
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=json.dumps(selected))]),
        usage_metadata=llm_response.usage_metadata,
        model_version=llm_response.model_version,
        custom_metadata={
            "role": role,
            "accepted": selected is not None,
            "duration_ms": round((perf_counter() - state[f"temp:start:{role}"]) * 1000, 2),
        },
    )


class Review(BaseAgent):
    """Skip short routes and stop before the next stage on any rejected handoff."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if not ctx.session.state.get("temp:cards"):
            return
        for stage, keys in zip(
            self.sub_agents, (SPECIALISTS, ("critique",), ("report",)), strict=True
        ):
            # Let each already-started branch close its own tracing spans before
            # propagating errors. Do not start critique or report on a failed stage.
            errors = []
            token = _branch_errors.set(errors)
            try:
                async with aclosing(stage.run_async(ctx)) as events:
                    async for event in events:
                        yield event
            finally:
                _branch_errors.reset(token)
            if errors:
                raise ExceptionGroup("Specialist inference failed", errors)
            if not all(ctx.session.state.get(f"temp:pick:{key}") for key in keys):
                return


def build_team(models: Mapping[str, BaseLlm]) -> SequentialAgent:
    """All roles are mandatory. No implicit model or transport fallback."""
    if set(models) != set(ROLES) or not all(
        isinstance(model, BaseLlm) for model in models.values()
    ):
        raise ValueError("The team needs exactly six configured ADK models.")

    def analyst(role: str) -> LlmAgent:
        return LlmAgent(
            name=role,
            model=models[role],
            instruction=handoff.instruction(role),
            disallow_transfer_to_parent=True,
            disallow_transfer_to_peers=True,
            include_contents="none",
            before_model_callback=_prepare,
            after_model_callback=_accept,
            on_model_error_callback=_defer_failure if role in SPECIALISTS else None,
        )

    parallel = ParallelAgent(
        name="IndependentChecks", sub_agents=[analyst(role) for role in SPECIALISTS]
    )
    review = Review(name="Review", sub_agents=[parallel, analyst("critique"), analyst("report")])
    return SequentialAgent(
        name="GrantTeam",
        sub_agents=[
            navigator(models["orchestrator"], name="orchestrator", on_result=_route),
            review,
            BriefWriter(name="BriefWriter"),
        ],
    )
