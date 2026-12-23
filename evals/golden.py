"""Grade the actual ADK trajectory, user-visible evidence and session effects."""

import re
from copy import deepcopy
from pathlib import Path
from typing import Literal

from google.adk.models.base_llm import BaseLlm
from pydantic import BaseModel, ConfigDict, Field

from grantmatch.planner import READ_TOOLS, call, parse
from grantmatch.runtime import APP, USER, Conversation

DATASET = Path(__file__).with_name("golden.json")


class Case(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    setup: list[str] = Field(max_length=3)
    prompt: str = Field(min_length=1, max_length=240)
    tool: str
    args: dict
    expect: dict
    contains: list[str] = Field(min_length=1)


class Suite(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: Literal[1]
    cases: list[Case] = Field(min_length=1, max_length=100)

    @classmethod
    def load(cls, path: Path = DATASET):
        suite = cls.model_validate_json(path.read_bytes())
        for field in ("id", "prompt"):
            if len({getattr(c, field) for c in suite.cases}) != len(suite.cases):
                raise ValueError(f"Duplicate {field} in the evaluation dataset")
        for case in suite.cases:
            if parse(case.prompt) is not None or not case.prompt.strip():
                raise ValueError(f"{case.id}: the scored prompt must require inference")
            if not all(parse(text) for text in case.setup):
                raise ValueError(f"{case.id}: setup must consist only of local commands")
            if (
                case.tool not in READ_TOOLS
                or not {"action", "status"} <= case.expect.keys()
                or not all(case.contains)
            ):
                raise ValueError(f"{case.id}: missing or unsupported gold assertions")
        return suite


class ReplayModel(BaseLlm):
    """Replay a captured tool prediction by input, never by consulting a gold label."""

    model: str = "recorded-predictions"
    predictions: dict[str, dict]

    async def generate_content_async(self, llm_request, stream=False):
        prompt = llm_request.contents[-1].parts[0].text
        predicted = self.predictions[prompt]
        yield call(predicted["tool"], **predicted["args"])


async def session_state(chat: Conversation) -> dict:
    session = await chat.runner.session_service.get_session(
        app_name=APP, user_id=USER, session_id=chat.session_id
    )
    return deepcopy(session.state)


def matches_version(requested: str, returned: str) -> bool:
    """Accept the requested ID or a numbered release of that exact family."""
    return bool(
        requested and returned and re.fullmatch(re.escape(requested) + r"(?:-[0-9]{3})?", returned)
    )


def failed_checks(
    case: Case, calls: list[dict], trace: list[dict], reply: dict, unchanged: bool, *, live: bool
) -> list[str]:
    failures = []
    if [step["stage"] for step in trace] != ["route", "tool", "brief"] or len(
        {step["trace_id"] for step in trace}
    ) != 1:
        failures.append("trajectory")
    route = trace[0] if trace else {}
    if route.get("origin") != "model":
        failures.append("no_inference")
    if not route.get("accepted"):
        failures.append("invalid_model_output")
    if live and (not route.get("model_version") or (route.get("tokens") or 0) <= 0):
        failures.append("missing_provider_evidence")
    if len(calls) != 1 or calls[0]["tool"] != case.tool:
        failures.append("tool")
    if len(calls) != 1 or calls[0]["args"] != case.args:
        failures.append("arguments")
    for field, expected in case.expect.items():
        if field not in reply or reply[field] != expected:
            failures.append(f"fact:{field}")
    if any(fragment.casefold() not in reply["text"].casefold() for fragment in case.contains):
        failures.append("brief")
    if not unchanged:
        failures.append("state_changed")
    return failures


async def evaluate(case: Case, model: BaseLlm, *, live: bool) -> dict:
    """One fresh session; only the last turn can call the model. No prompts in reports."""
    trace = []
    async with Conversation(model=model, trace=trace.append) as chat:
        for setup in case.setup:
            trace.clear()
            reply = await chat.send(setup)
            if reply["status"] != "ok" or trace[0]["origin"] != "command":
                raise RuntimeError(f"{case.id}: setup failed")
        before = await session_state(chat)
        trace.clear()
        answer = await chat.send(case.prompt)
        unchanged = before == await session_state(chat)
        failures = failed_checks(case, chat.last_calls, trace, answer, unchanged, live=live)
        route = trace[0] if trace else {}
        if (
            live
            and route.get("model_version")
            and not matches_version(model.model, route["model_version"])
        ):
            failures.append("provider_mismatch")
        return {
            "id": case.id,
            "expected_tool": case.tool,
            "actual_tool": route.get("tool"),
            "issues": failures,
            "elapsed_ms": trace[-1]["elapsed_ms"] if trace else None,
            "model_version": route.get("model_version"),
            "tokens": route.get("tokens"),
        }
