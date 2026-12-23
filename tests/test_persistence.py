"""A stored session survives a new conversation. Invocation-only state never does."""

import asyncio

import pytest

from evals.golden import session_state
from grantmatch.runtime import Conversation
from grantmatch.vertex import ConfigurationError


def test_stored_session_resumes_and_other_names_stay_separate(tmp_path):
    store = tmp_path / "sessions.db"

    async def run():
        async with Conversation(store=store) as first:
            assert not first.resumed and first.session_id == "default"
            await first.send("match spark 12000")
            await first.send("save G01")
            assert (await first.send("what if 8000"))["ranked"][0] == "G02"
        assert store.is_file()

        async with Conversation(store=store) as again:
            assert again.resumed
            assert (await again.send("saved"))["saved"] == ["G01"]
            # The preview from the earlier run was never committed.
            assert (await again.send("why G02"))["amount"] == 12000
            state = await session_state(again)
            assert state["applicant_id"] == "spark" and state["amount"] == 12000
            assert not any(key.startswith("temp:") for key in state)

        async with Conversation(store=store, session="second-plan") as other:
            assert not other.resumed
            assert (await other.send("saved"))["saved"] == []
            assert (await other.send("why G02"))["status"] == "needs_input"

        async with Conversation(store=store) as third:
            assert (await third.send("reset"))["status"] == "ok"
        async with Conversation(store=store) as fourth:
            assert fourth.resumed
            assert (await fourth.send("saved"))["saved"] == []
            assert (await fourth.send("why G02"))["status"] == "needs_input"

    asyncio.run(run())


def test_pending_question_survives_a_restart(tmp_path):
    store = tmp_path / "sessions.db"

    async def run():
        async with Conversation(store=store, session="tide") as first:
            assert (await first.send("match tide"))["status"] == "needs_input"
        async with Conversation(store=store, session="tide") as again:
            reply = await again.send("8000")
            assert reply["status"] == "ok" and reply["applicant_id"] == "tide"

    asyncio.run(run())


def test_default_conversations_stay_in_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        async with Conversation() as chat:
            assert not chat.resumed
            await chat.send("match spark 12000")
        async with Conversation() as fresh:
            assert (await fresh.send("why G02"))["status"] == "needs_input"

    asyncio.run(run())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["", "Bad Name", "-leading", "a" * 33, "../escape", 7])
def test_session_names_are_restricted(tmp_path, name):
    with pytest.raises(ConfigurationError, match="Name a session"):
        Conversation(store=tmp_path / "sessions.db", session=name)


def test_setup_errors_are_explicit_and_do_not_echo_paths(tmp_path):
    with pytest.raises(ConfigurationError, match="needs a store"):
        Conversation(session="orphan")
    with pytest.raises(ConfigurationError, match="existing folder"):
        Conversation(store=tmp_path)
    with pytest.raises(ConfigurationError, match="existing folder"):
        Conversation(store=tmp_path / "missing" / "sessions.db")
    garbage = tmp_path / "garbage.db"
    garbage.write_text("this is not a database")
    with pytest.raises(ConfigurationError, match="Cannot open") as caught:
        Conversation(store=garbage)
    assert str(tmp_path) not in str(caught.value)
