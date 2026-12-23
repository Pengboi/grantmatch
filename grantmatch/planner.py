"""A bounded command grammar, with an optional interpret-only model for read requests."""

import json
import re
from collections.abc import AsyncGenerator, Iterator

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from .catalog import APPLICANTS, GRANTS
from .context import digest
from .responses import answer_part
from .scoring import MAX_AMOUNT, MIN_AMOUNT

READ_TOOLS = (
    "explore_grants",
    "preview_budget",
    "explain_grant",
    "show_shortlist",
    "recall_decisions",
    "guide",
)
MAX_QUERY = 120
MONEY = r"\$?([0-9]{1,7}|[0-9]{1,3}(?:,[0-9]{3}){1,2})"


def call(name: str, **args) -> LlmResponse:
    part = types.Part.from_function_call(name=name, args=args)
    return LlmResponse(content=types.Content(role="model", parts=[part]))


def _dollars(token: str) -> int:
    return int(token.replace(",", ""))


def parse(text: str) -> LlmResponse | None:
    """Full matches only: a second, unrelated instruction cannot trigger a write.

    A trailing question mark is accepted on read commands alone, so a question can
    never commit a budget, save a grant or reset the session.
    """
    if len(text) > 240:
        return None
    line = " ".join(text.lower().split())
    found = _command(line.removesuffix("?"))
    if found and line.endswith("?"):
        if found.content.parts[0].function_call.name not in READ_TOOLS:
            return None
    return found


def _command(line: str) -> LlmResponse | None:
    if line in ("help", "saved", "reset"):
        return call({"help": "guide", "saved": "show_shortlist", "reset": "reset_session"}[line])
    if m := re.fullmatch(r"(why|save) (g[0-9]{2})", line):
        return call("explain_grant" if m[1] == "why" else "save_grant", grant_id=m[2].upper())
    if m := re.fullmatch(r"(?:match|find grants for) ([a-z]+)(?: (?:for )?" + MONEY + ")?", line):
        args = {"amount": _dollars(m[2])} if m[2] is not None else {}
        return call("find_grants", applicant_id=m[1], **args)
    if m := re.fullmatch(r"what if (?:we request )?" + MONEY, line):
        return call("preview_budget", amount=_dollars(m[1]))
    if m := re.fullmatch(MONEY, line):
        return call("find_grants", applicant_id="", amount=_dollars(m[1]))
    if m := re.fullmatch(rf"recall (.{{1,{MAX_QUERY}}})", line):
        return call("recall_decisions", query=m[1])
    return None


class LocalPlanner(BaseLlm):
    """ADK's model interface backed by a grammar, not a trained or hosted model."""

    model: str = "local-command-grammar"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        parts = (llm_request.contents[-1].parts or []) if llm_request.contents else []
        text = parts[0].text if len(parts) == 1 else None
        yield parse(text or "") or call("guide", invalid=True)


def _tool_results(events) -> Iterator[dict]:
    for event in events:
        for response in event.get_function_responses():
            if isinstance(response.response, dict):
                yield response.response


def route_locally(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse | None:
    """Explicit commands stay local. A model gets a compacted summary, never past turns."""
    current = callback_context.user_content
    parts = current.parts if current else None
    if not parts or len(parts) != 1 or not parts[0].text or len(parts[0].text) > 240:
        return call("guide", invalid=True)
    if local := parse(parts[0].text):
        return local
    # Replace the transcript with typed outcomes: bounded in size and free of earlier text.
    summary = digest(callback_context.state, _tool_results(callback_context.session.events))
    llm_request.contents = [current]
    if summary:
        note = json.dumps({"session_summary": summary}, separators=(",", ":"))
        llm_request.contents.insert(0, types.Content(role="user", parts=[types.Part(text=note)]))
    # Narrow both the model's visible schemas and its allowed outputs. The ADK
    # dispatcher retains the other tools for explicit, locally parsed commands.
    for tool in llm_request.config.tools or []:
        if tool.function_declarations:
            tool.function_declarations = [
                fn for fn in tool.function_declarations if fn.name in READ_TOOLS
            ]
    llm_request.config.tool_config = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(
            mode="ANY", allowed_function_names=list(READ_TOOLS)
        )
    )
    llm_request.config.automatic_function_calling = types.AutomaticFunctionCallingConfig(
        disable=True
    )
    return None


def restrict_interpretation(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> LlmResponse:
    """Accept exactly one well-typed read call. Never use model prose for a decision."""
    if llm_response.partial:
        return LlmResponse(partial=True)
    part = answer_part(llm_response)
    decision = None
    if part and (candidate := part.function_call):
        decision = _validate_call(candidate.name, candidate.args or {})
    # A bad response and an intentional decline both lead to safe help, but they
    # must never receive the same evaluation credit. Keep provider usage evidence.
    safe = decision or call("guide", invalid=True)
    safe.custom_metadata = {"interpreted": True, "accepted": decision is not None}
    safe.usage_metadata = llm_response.usage_metadata
    safe.model_version = llm_response.model_version
    return safe


def _validate_call(name: str, args: dict) -> LlmResponse | None:
    if name == "show_shortlist" and not args:
        return call(name)
    if name == "guide" and set(args) == {"invalid"} and args["invalid"] is True:
        return call(name, invalid=True)
    if name == "explain_grant" and set(args) == {"grant_id"}:
        key = args["grant_id"]
        if isinstance(key, str) and key in GRANTS:
            return call(name, grant_id=key)
    if name == "recall_decisions" and set(args) == {"query"}:
        query = " ".join(args["query"].split()) if isinstance(args["query"], str) else ""
        return call(name, query=query) if 0 < len(query) <= MAX_QUERY else None
    amount = args.get("amount")
    # Some function-calling transports return JSON numbers as integral floats.
    if type(amount) is float and amount.is_integer():
        amount = int(amount)
    if type(amount) is not int or not MIN_AMOUNT <= amount <= MAX_AMOUNT:
        return None
    if name == "preview_budget" and set(args) == {"amount"}:
        return call(name, amount=amount)
    if name == "explore_grants" and set(args) == {"applicant_id", "amount"}:
        key = args["applicant_id"]
        if isinstance(key, str) and key in APPLICANTS:
            return call(name, applicant_id=key, amount=amount)
    return None
