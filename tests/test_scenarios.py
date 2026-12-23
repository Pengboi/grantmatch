"""Replay each scenario in a fresh conversation, checking facts rather than prose."""

import asyncio
import json
from pathlib import Path

import pytest

from grantmatch.runtime import Conversation

SCENARIOS = json.loads(
    (Path(__file__).resolve().parents[1] / "evals" / "scenarios.json").read_text(encoding="utf-8")
)
ACTIONS = {"match", "why", "what_if", "save", "saved", "recall", "reset", "help", "invalid"}


def _check_reasons(reasons):
    assert isinstance(reasons, list)
    assert all(isinstance(reason, str) and reason.strip() for reason in reasons)


def _check_reply(reply, expected):
    assert isinstance(reply, dict)
    assert isinstance(reply["text"], str) and reply["text"].strip()
    assert reply["action"] in ACTIONS
    assert reply["status"] == expected["status"]

    if reply["status"] in {"ok", "no_match"}:
        if reply["action"] in {"match", "what_if"}:
            ranked, excluded = reply["ranked"], reply["excluded"]
            assert isinstance(reply["applicant_id"], str)
            assert type(reply["amount"]) is int
            assert isinstance(ranked, list) and isinstance(excluded, dict)
            assert bool(ranked) == (reply["status"] == "ok")
            assert all(isinstance(grant, str) for grant in ranked)
            assert len(ranked) == len(set(ranked))
            assert set(ranked).isdisjoint(excluded)
            for grant, reasons in excluded.items():
                assert isinstance(grant, str) and reasons
                _check_reasons(reasons)
        elif reply["action"] == "why":
            assert isinstance(reply["eligible"], bool)
            assert type(reply["amount"]) is int
            _check_reasons(reply["reasons"])
            assert reply["eligible"] or reply["reasons"]

    # Only constrain the ranking and exclusion evidence relevant to this turn.
    for field, value in expected.items():
        if field == "first":
            assert reply["ranked"][:1] == [value]
        elif field == "includes":
            assert set(value) <= set(reply["ranked"])
        elif field == "excludes":
            assert set(value) <= set(reply["excluded"])
        else:
            assert reply[field] == value, field


async def _replay(scenario):
    async with Conversation() as chat:
        for turn, (command, expected) in enumerate(scenario["turns"], start=1):
            try:
                _check_reply(await chat.send(command), expected)
            except Exception as exc:
                exc.add_note(f"{scenario['name']}, turn {turn}: {command!r}")
                raise


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda case: case["name"])
def test_scenario(scenario):
    asyncio.run(_replay(scenario))
