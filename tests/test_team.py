"""The orchestrator is the only role with tools. Validate real ADK scheduling offline."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from google.adk.agents import LlmAgent, ParallelAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import Client, types

from evals.golden import session_state
from grantmatch.planner import call
from grantmatch.roles import ROLES, load_models
from grantmatch.runtime import Conversation
from grantmatch.team import SPECIALISTS, build_team
from grantmatch.vertex import VertexPlanner, provider_error


def test_concurrent_failures_hide_provider_details():
    error = ExceptionGroup("private details", [TimeoutError("first"), ValueError("second")])
    assert provider_error(error) == "TimeoutError; ValueError"


QUESTION = "Show funding options for Spark for $12,000 with a budget trade-off."
ORDER = ["strategy", "discovery", "eligibility", "critique"]


def decision(role, body):
    if role == "report":
        return {"order": ORDER}
    pick = {"card_id": next(iter(body["cards"]))}
    if role == "critique":
        pick["approved"] = True
    return pick


class Participant(BaseLlm):
    barrier: object = None
    defect: str = ""

    async def generate_content_async(self, llm_request, stream=False):
        assert not stream
        if self.defect == "partial":
            yield LlmResponse(
                partial=True,
                content=types.Content(role="model", parts=[types.Part(text="unavailable")]),
            )
        if self.model == "orchestrator":
            if self.defect == "empty":
                return
            if self.defect == "forbidden":
                yield call("reset_session")
            else:
                result = call("explore_grants", applicant_id="spark", amount=12000)
                if self.defect == "metadata":
                    result.content.parts.insert(
                        0, types.Part(text="auxiliary fixture", thought=True)
                    )
                if self.defect == "interrupt":
                    result.interrupted = True
                yield result
            return
        assert not llm_request.tools_dict
        assert len(llm_request.contents) == 1
        text = llm_request.contents[0].parts[0].text
        assert QUESTION not in text and "moss" not in text
        body = json.loads(text)
        assert "tradeoff" in body["topics"]
        assert llm_request.config.response_json_schema["type"] == "object"
        if self.model in SPECIALISTS:
            assert "selected" not in body
            if self.barrier is not None:
                # A serial implementation deadlocks here and fails the short timeout.
                await asyncio.wait_for(self.barrier.wait(), timeout=2.0)
        elif self.model == "critique":
            assert set(body["selected"]) == set(SPECIALISTS)
        else:
            assert body["selected"]["critique"]["approved"] is True
        output = decision(self.model, body)
        if self.defect == "bogus":
            output = {"card_id": "unknown_card"}
        if self.defect == "veto":
            output["approved"] = False
        if self.defect == "write":
            yield call("reset_session")
            return
        if self.defect == "timeout":
            raise TimeoutError("synthetic timeout")
        parts = [types.Part(text=json.dumps(output))]
        if self.defect == "metadata":
            parts.insert(0, types.Part(text="auxiliary fixture", thought=True))
        yield LlmResponse(content=types.Content(role="model", parts=parts))


def participants(role=None, defect="", barrier=None):
    return {
        r: Participant(model=r, defect=defect if r == role else "", barrier=barrier) for r in ROLES
    }


def test_agent_shape_and_no_implicit_provider():
    team = participants()
    root = build_team(team)
    router, review, writer = root.sub_agents
    assert writer.name == "BriefWriter" and router.tools
    assert isinstance(review.sub_agents[0], ParallelAgent)
    for name in ROLES:
        agent = root.find_agent(name)
        assert isinstance(agent, LlmAgent)
        assert agent.disallow_transfer_to_parent and agent.disallow_transfer_to_peers
        if name != "orchestrator":
            assert not agent.tools and agent.include_contents == "none"
    with pytest.raises(ValueError):
        build_team({})
    with pytest.raises(ValueError):
        Conversation(team=team, model=team["report"])


def test_parallel_fanout_and_private_transient_state():
    async def run():
        trace = []
        async with Conversation(
            team=participants(barrier=asyncio.Barrier(3)), trace=trace.append
        ) as chat:
            for command in ["match moss 8000", "save G05", "why G05", "what if 19000"]:
                assert "review" not in await chat.send(command)
            assert not any(e.get("origin") == "model" for e in trace)
            before = await session_state(chat)
            trace.clear()
            result = await chat.send(QUESTION)
            assert result["review"] == "complete" and result["ranked"] == ["G01", "G04"]
            assert [s.split(":")[0].lower() for s in result["text"].splitlines()[-4:]] == ORDER
            assert await session_state(chat) == before
            assert [e["stage"] for e in trace] == ["route", "tool", *["analysis"] * 5, "brief"]
            assert set(e["agent"] for e in trace[2:5]) == set(SPECIALISTS)
            assert [e["agent"] for e in trace[5:7]] == ["critique", "report"]
            assert len({e["trace_id"] for e in trace}) == 1
            assert all("duration_ms" in e for e in trace[2:7])
            assert not any(
                word in json.dumps(trace) for word in ("G01", "spark", QUESTION, chat.session_id)
            )
            short = await chat.send("saved")
            assert short["saved"] == ["G05"] and "review" not in short

    asyncio.run(run())


@pytest.mark.parametrize(
    ("role", "defect", "count"),
    [
        ("strategy", "bogus", 4),
        ("discovery", "write", 4),
        ("critique", "veto", 5),
        ("report", "bogus", 6),
    ],
)
def test_bad_handoff_rejects_whole_panel_and_stops(role, defect, count):
    async def run():
        events = []
        async with Conversation(team=participants(role, defect), trace=events.append) as chat:
            await chat.send("match moss 8000")
            before = await session_state(chat)
            result = await chat.send(QUESTION)
            assert await session_state(chat) == before
            assert result["review"] == "withheld" and "review withheld" in result["text"]
            assert "Strategy:" not in result["text"]
            assert [c["tool"] for c in chat.last_calls] == ["explore_grants"]
            calls = [e for e in events if e.get("origin") == "model"]
            assert len(calls) == count
            assert [e["agent"] for e in calls if not e["accepted"]] == [role]

    asyncio.run(run())


@pytest.mark.parametrize("defect", ["forbidden", "interrupt"])
def test_blocked_orchestrator_has_no_downstream_actions(defect):
    async def run():
        events = []
        async with Conversation(
            team=participants("orchestrator", defect), trace=events.append
        ) as chat:
            await chat.send("match moss 8000")
            before = await session_state(chat)
            result = await chat.send(QUESTION)
            assert result["status"] == "invalid" and "review" not in result
            assert await session_state(chat) == before
            assert not any(e["stage"] == "analysis" for e in events)

    asyncio.run(run())


@pytest.mark.parametrize("role", ["discovery", "critique"])
def test_timeout_does_not_publish_a_partial_review(role, caplog):
    async def run():
        trace = []
        async with Conversation(team=participants(role, "timeout"), trace=trace.append) as chat:
            with pytest.raises(ExceptionGroup if role == "discovery" else TimeoutError):
                await chat.send(QUESTION)
            assert set(trace[-1]) == {"stage", "error_type", "trace_id", "elapsed_ms"}
            assert trace[-1]["error_type"] == "TimeoutError"
            assert trace[-1]["trace_id"] == trace[0]["trace_id"]
            assert trace[-1]["stage"] == "error" and "synthetic timeout" not in json.dumps(trace)
            assert not any(e.get("agent") == "report" for e in trace)
            assert (await chat.send("saved"))["saved"] == []

    asyncio.run(run())
    assert "Failed to detach context" not in caplog.text


@pytest.mark.parametrize("role", ["orchestrator", "discovery"])
@pytest.mark.parametrize("defect", ["partial", "metadata"])
def test_multipart_responses_trigger_only_one_decision(role, defect):
    async def run():
        events = []
        async with Conversation(team=participants(role, defect), trace=events.append) as chat:
            result = await chat.send(QUESTION)
            assert result["review"] == "complete"
            assert [c["tool"] for c in chat.last_calls] == ["explore_grants"]
            assert sum(e["stage"] == "analysis" for e in events) == 5
            assert "auxiliary fixture" not in json.dumps([result, events])

    asyncio.run(run())


def test_empty_stream_returns_a_clear_error():
    async def run():
        async with Conversation(team=participants("orchestrator", "empty")) as chat:
            with pytest.raises(RuntimeError, match="tool result and a brief"):
                await chat.send(QUESTION)

    asyncio.run(run())


def test_each_role_uses_selected_vertex_adapter_with_mocked_transport():
    async def run():
        targets = load_models()
        targets["strategy"] = "gemini-3.5-flash"
        clients = {}

        def adapter(role):
            client = Mock(spec=Client)
            client.vertexai = True

            async def reply(*, model, contents, config):
                assert model == targets[role]
                if role == "orchestrator":
                    content = call("explore_grants", applicant_id="spark", amount=12000).content
                else:
                    assert not config.tools and config.response_mime_type == "application/json"
                    assert config.response_json_schema["type"] == "object"
                    body = json.loads(contents[0].parts[0].text)
                    content = types.Content(
                        role="model", parts=[types.Part(text=json.dumps(decision(role, body)))]
                    )
                return types.GenerateContentResponse(
                    model_version=model,
                    usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=17),
                    candidates=[types.Candidate(content=content, finish_reason="STOP")],
                )

            clients[role] = client.aio.models.generate_content = AsyncMock(side_effect=reply)
            return VertexPlanner(model=targets[role], client=client)

        events = []
        async with Conversation(team={r: adapter(r) for r in ROLES}, trace=events.append) as chat:
            assert (await chat.send(QUESTION))["review"] == "complete"
        for generation in clients.values():
            generation.assert_awaited_once()
        assert sum(e.get("tokens", 0) for e in events) == 102
        assert {e["agent"]: e["model_version"] for e in events if "model_version" in e} == {
            r: targets[r] for r in ROLES
        }

    asyncio.run(run())
