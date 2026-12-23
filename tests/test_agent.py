"""Exercise the actual ADK runner and tool boundary without calling any hosted model."""

import asyncio
import json
import socket

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from evals.golden import session_state
from grantmatch.agent import root_agent
from grantmatch.planner import call
from grantmatch.runtime import APP, USER, Conversation


class ScriptedModel(BaseLlm):
    """Deliberately untrusted interpreter used only in this test suite."""

    model: str = "scripted"
    reply: LlmResponse
    seen: list[str] = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.extend(
            part.text for turn in llm_request.contents for part in turn.parts if part.text
        )
        yield self.reply


def test_offline_with_no_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Offline demo must not make an outbound connection")

    monkeypatch.setattr(socket.socket, "connect", unexpected)

    async def run():
        async with Conversation() as chat:
            match = await chat.send("Find grants for Spark for $12,000")
            assert match["alternative"] == {
                "grant_id": "G02",
                "score": 100,
                "amount": 8000,
                "delta": -4000,
            }
            expired = await chat.send("why G03")
            assert not expired["eligible"] and expired["alternative"] is None
            what_if = await chat.send("What if we request $8,000?")
            assert what_if["gained"] == ["G02"] and not what_if["lost"]
            assert what_if["baseline"] == 12000
            assert "Equipment list" in what_if["text"]
            assert (await chat.send("why G02"))["amount"] == 12000

    asyncio.run(run())


def test_native_tools_have_schemas_and_context_is_not_a_model_argument():
    navigator, writer = root_agent.sub_agents
    assert writer.name == "BriefWriter"
    assert len(navigator.tools) == 9
    for tool in navigator.tools:
        declaration = tool._get_declaration()
        assert declaration.name == tool.name and declaration.description
        assert "tool_context" not in declaration.model_dump_json(exclude_none=True)


def test_trace_and_state_boundaries():
    async def run():
        trace = []
        async with Conversation(trace=trace.append) as chat:
            await chat.send("match spark 12000")
            await chat.send("save G01")
            await chat.send("not-a-command-do-not-log-me")
            session = await chat.runner.session_service.get_session(
                app_name=APP, user_id=USER, session_id=chat.session_id
            )
            assert session.state["saved"] == ["G01"]
            assert not any(k.startswith("temp:") for k in session.state)
            assert [t["stage"] for t in trace] == ["route", "tool", "brief"] * 3
            assert len({t["trace_id"] for t in trace}) == 3
            assert trace[1]["eligible"] == 2 and trace[1]["excluded"] == 6
            assert trace[-1]["status"] == "invalid"
            assert {t["trace_id"] for t in trace} == {
                e.invocation_id for e in session.events if e.author != "user"
            }
            assert all(t["elapsed_ms"] >= 0 for t in trace)
            assert not any(
                s in json.dumps(trace) for s in ["spark", "do-not-log-me", "G01", chat.session_id]
            )

    asyncio.run(run())


def test_independent_sessions_and_same_session_concurrency():
    async def run():
        async with Conversation() as first, Conversation() as second:
            await asyncio.gather(first.send("match spark 8000"), second.send("match tide 8000"))
            await asyncio.gather(first.send("save G01"), first.send("save G02"))
            assert set((await first.send("saved"))["saved"]) == {"G01", "G02"}
            assert (await second.send("saved"))["saved"] == []
            assert not (await second.send("why G02"))["eligible"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "invalid",
    [
        "match spark 3,00",
        "match spark 1.2",
        "match spark 1000001",
        "match spark 0",
        "save G01 and reset",
        "save G01; save G02",
        "x" * 241,
    ],
)
def test_malformed_turn_does_not_mutate_selection(invalid):
    async def run():
        async with Conversation() as chat:
            await chat.send("match moss 8000")
            assert (await chat.send(invalid))["status"] == "invalid"
            assert (await chat.send("why G05"))["eligible"]
            assert (await chat.send("saved"))["saved"] == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "question", ["match spark 8000?", "save G05?", "reset?", "12000?", "match tide?"]
)
def test_a_question_never_changes_the_selection(question):
    async def run():
        async with Conversation() as chat:
            await chat.send("match moss 8000")
            before = await session_state(chat)
            assert (await chat.send(question))["status"] == "invalid"
            assert await session_state(chat) == before

    asyncio.run(run())


def test_read_commands_accept_a_question_mark_and_hints_stay_relevant():
    async def run():
        async with Conversation() as chat:
            await chat.send("match moss 8000")
            assert (await chat.send("why G05?"))["eligible"]
            assert (await chat.send("what if 19000?"))["action"] == "what_if"
            assert (await chat.send("saved?"))["saved"] == []
            assert (await chat.send("why G05"))["amount"] == 8000
            unknown = await chat.send("why G2")
            assert unknown["status"] == "invalid" and "help" in unknown["text"]
            assert "$1" not in unknown["text"]
            listing = await chat.send("help?")
            assert listing["action"] == "help" and "$1 through $1,000,000" in listing["text"]

    asyncio.run(run())


def test_opt_in_interpretation_sees_a_typed_summary_not_past_turns_and_cannot_write():
    async def run():
        model = ScriptedModel(reply=call("explain_grant", grant_id="G02"))
        async with Conversation(model=model) as chat:
            assert (await chat.send("match spark 12000"))["status"] == "ok"
            assert not model.seen
            query = "Is G02 still an option at my current budget?"
            answer = await chat.send(query)
            assert answer["eligible"] is False and "$8,000" in answer["text"]
            summary, question = model.seen
            assert question == query and "match spark" not in summary
            assert json.loads(summary) == {
                "session_summary": {
                    "active": {"applicant_id": "spark", "amount": 12000, "saved": []},
                    "recent": [
                        {
                            "action": "match",
                            "status": "ok",
                            "applicant_id": "spark",
                            "amount": 12000,
                            "ranked": ["G01", "G04"],
                            "saved": [],
                        }
                    ],
                }
            }
            model.reply = call("preview_budget", amount=8000)
            assert (await chat.send("Could I get by with eight thousand?"))["ranked"][0] == "G02"
            assert (await chat.send("save G01"))["saved"] == ["G01"]
            malformed = [
                call("reset_session"),
                call("save_grant", grant_id="G04"),
                call("find_grants", applicant_id="tide", amount=8000),
                call("preview_budget", amount=True),
                call("preview_budget", amount=-1),
                call("explain_grant", grant_id="G01", extra="bad"),
                LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text="Granted!")])
                ),
                LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(name="show_shortlist", args={}),
                            types.Part.from_function_call(name="reset_session", args={}),
                        ],
                    )
                ),
            ]
            for response in malformed:
                model.reply = response
                rejected = await chat.send("An ambiguous request")
                assert rejected["status"] == "invalid", response
            assert (await chat.send("saved"))["saved"] == ["G01"]
            assert (await chat.send("why G01"))["amount"] == 12000

    asyncio.run(run())
