"""Long-term memory: vector search across sessions, consolidated off the reply path."""

import asyncio
import math

from google.adk.models.base_llm import BaseLlm

from evals.golden import session_state
from grantmatch.memory import DIMENSIONS, DecisionMemory, embed, notes_for
from grantmatch.planner import call
from grantmatch.runtime import Conversation


class Scripted(BaseLlm):
    model: str = "scripted"
    reply: object = None

    async def generate_content_async(self, llm_request, stream=False):
        yield self.reply


def _similarity(left: str, right: str) -> float:
    return sum(a * b for a, b in zip(embed(left), embed(right), strict=True))


def test_embedding_is_deterministic_unit_length_and_lexical():
    vector = embed("Spark Youth Lab shortlisted G02 Youth Robotics Microgrant")
    assert len(vector) == DIMENSIONS and vector == embed(
        "spark youth lab SHORTLISTED g02 youth robotics microgrant"
    )
    assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-6)
    assert embed("the of and") == [0.0] * DIMENSIONS
    note = "Spark Youth Lab shortlisted G02 Youth Robotics Microgrant at $8,000."
    assert _similarity("robotics", note) > 0.2
    assert _similarity("robotic grants for youth", note) > _similarity("robotics", note)
    assert abs(_similarity("harbor dredging", note)) < 0.05


def test_notes_describe_the_committed_selection_only():
    assert notes_for({}) == {}
    assert notes_for({"applicant_id": "spark", "amount": None, "saved": []}) == {}
    notes = notes_for({"applicant_id": "spark", "amount": 8000, "saved": ["G02", "G99"]})
    assert set(notes) == {"request", "saved:G02"}
    assert notes["request"] == (
        "Spark Youth Lab requested $8,000. "
        "Leading grant: G02 Youth Robotics Microgrant (fit 100/100); 3 eligible."
    )
    assert "Youth Robotics Microgrant at $8,000" in notes["saved:G02"]
    assert (
        "No grant was eligible" in notes_for({"applicant_id": "moss", "amount": 1000000})["request"]
    )


def test_another_session_recalls_and_memory_follows_later_changes(tmp_path):
    store = tmp_path / "sessions.db"

    async def run():
        async with Conversation(store=store, session="spring") as first:
            await first.send("match spark 8000")
            await first.send("save G02")
            mine = await first.send("recall robotics shortlist")
            assert mine["status"] == "ok" and "(this session)" in mine["text"]

        async with Conversation(store=store, session="autumn") as second:
            before = await session_state(second)
            found = await second.send("recall robotics shortlist")
            assert found["action"] == "recall" and found["status"] == "ok"
            assert found["notes"][0]["session"] == "spring"
            assert found["notes"][0]["text"].startswith("Spark Youth Lab shortlisted G02")
            assert found["notes"][0]["score"] > found["notes"][-1]["score"] > 0
            assert "(session spring)" in found["text"]
            # Reading memory changes nothing, and unrelated words find nothing.
            assert await session_state(second) == before
            nothing = await second.send("recall harbor dredging")
            assert nothing["status"] == "no_match" and nothing["notes"] == []
            assert "Nothing remembered" in nothing["text"]
            assert (await second.send("recall robotics?"))["status"] == "ok"

        # Raising the budget drops G02 from the shortlist, so its note must go too.
        async with Conversation(store=store, session="spring") as first:
            assert (await first.send("match spark 12000"))["removed"] == ["G02"]
        async with Conversation(store=store, session="autumn") as second:
            assert (await second.send("recall robotics"))["status"] == "no_match"
            request = await second.send("recall spark request")
            assert [note["text"] for note in request["notes"]] == [
                "Spark Youth Lab requested $12,000. "
                "Leading grant: G01 Regional STEM Access Fund (fit 70/100); 2 eligible."
            ]

        async with Conversation(store=store, session="spring") as first:
            await first.send("reset")
        async with Conversation(store=store, session="autumn") as second:
            assert (await second.send("recall spark request"))["status"] == "no_match"

    asyncio.run(run())


def test_reply_returns_before_consolidation_finishes():
    async def run():
        async with Conversation() as chat:
            started, release = asyncio.Event(), asyncio.Event()
            real = chat.memory.add_session_to_memory

            async def slow(session):
                started.set()
                await release.wait()
                await real(session)

            chat.memory.add_session_to_memory = slow
            reply = await chat.send("match spark 8000")
            # The answer is already here; the memory write has not been allowed to finish.
            assert reply["status"] == "ok" and not release.is_set()
            await started.wait()
            assert (
                await chat.memory.search_memory(
                    app_name="grantmatch", user_id="demo", query="spark"
                )
            ).memories == []
            release.set()
            # The next turn waits for the pending consolidation, so recall is consistent.
            found = await chat.send("recall spark request")
            assert found["status"] == "ok" and "requested $8,000" in found["notes"][0]["text"]

    asyncio.run(run())


def test_failed_consolidation_is_reported_and_never_breaks_a_turn():
    async def run():
        trace = []
        async with Conversation(trace=trace.append) as chat:

            async def broken(session):
                raise OSError("disk detail that must stay private")

            chat.memory.add_session_to_memory = broken
            assert (await chat.send("match spark 8000"))["status"] == "ok"
            trace.clear()
            assert (await chat.send("saved"))["saved"] == []
            assert trace[0] == {"trace_id": None, "stage": "memory", "error_type": "OSError"}
            assert [event["stage"] for event in trace[1:]] == ["route", "tool", "brief"]
            # Reads do not schedule consolidation, so nothing is pending now.
            trace.clear()
            await chat.send("why G02")
            assert [event["stage"] for event in trace] == ["route", "tool", "brief"]

    asyncio.run(run())


def test_memory_never_holds_what_the_user_typed():
    async def run():
        async with Conversation() as chat:
            await chat.send("match spark 8000")
            await chat.send("please remember my zanzibar plan")
            assert (await chat.send("recall zanzibar"))["status"] == "no_match"

    asyncio.run(run())


def test_hosted_interpreter_can_request_recall_with_checked_arguments():
    async def run():
        model = Scripted(reply=call("recall_decisions", query="  robotics   grant "))
        async with Conversation(model=model) as chat:
            await chat.send("match spark 8000")
            await chat.send("save G02")
            found = await chat.send("What did we decide about robotics earlier?")
            assert found["action"] == "recall" and found["query"] == "robotics grant"
            assert chat.last_calls == [
                {"tool": "recall_decisions", "args": {"query": "robotics grant"}}
            ]
            for bad in (
                call("recall_decisions", query=""),
                call("recall_decisions", query="x" * 121),
                call("recall_decisions", query=7),
                call("recall_decisions", query="robotics", session="other"),
            ):
                model.reply = bad
                assert (await chat.send("An unclear request"))["status"] == "invalid"

    asyncio.run(run())


def test_search_is_scoped_to_one_user_and_ranks_by_similarity():
    async def run():
        memory = DecisionMemory()
        memory._sync("grantmatch", "ana", "s1", {"request": "Spark Youth Lab requested $8,000."})
        memory._sync(
            "grantmatch",
            "ana",
            "s2",
            {
                "request": "Tide Harbor Guild requested $8,000.",
                "saved:G06": "Tide Harbor Guild shortlisted G06 Harbor Stewardship Fund.",
            },
        )
        memory._sync("grantmatch", "ben", "s3", {"request": "Tide Harbor Guild requested $9,000."})
        found = await memory.search_memory(
            app_name="grantmatch", user_id="ana", query="harbor fund"
        )
        assert [entry.id for entry in found.memories] == ["s2:saved:G06", "s2:request"]
        assert all(entry.custom_metadata["session"] == "s2" for entry in found.memories)
        other = await memory.search_memory(app_name="grantmatch", user_id="cy", query="harbor")
        assert other.memories == []
        memory.close()

    asyncio.run(run())


def test_recall_needs_words_to_search_for():
    async def run():
        async with Conversation() as chat:
            for bare in ("recall", "recall   "):
                assert (await chat.send(bare))["status"] == "invalid"

    asyncio.run(run())
