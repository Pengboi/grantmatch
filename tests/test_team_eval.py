"""Team recordings check execution, not provider access or a trained model's accuracy."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from evals.golden import Suite
from evals.team import CASES, RECORDING, evaluate_team, replay_team, team_checks
from grantmatch.catalog import APPLICANTS, AS_OF, GRANTS
from grantmatch.roles import ROLES
from grantmatch.runtime import Conversation
from grantmatch.team import needs_panel

CASES_TO_TEST = Suite.load(CASES).cases


def fixture(case):
    data = json.loads(RECORDING.read_text())
    assert data[case.id]["prompt"] == case.prompt
    return replay_team(data[case.id])


@pytest.mark.parametrize("case", CASES_TO_TEST, ids=lambda case: case.id)
def test_team_story(case):
    row = asyncio.run(evaluate_team(case, fixture(case), live=False))
    assert row["issues"] == [], row
    assert row["tokens"] is None and "judge" not in row
    assert len(row["calls"]) == (6 if needs_panel(case.expect) else 1)


def test_no_live_credit_for_team_replay():
    case = CASES_TO_TEST[0]
    row = asyncio.run(evaluate_team(case, fixture(case), live=True))
    assert {f"missing_usage:{role}" for role in ROLES} <= set(row["issues"])


def test_rejected_critique_skips_report_and_judge(monkeypatch):
    case = CASES_TO_TEST[0]
    team = fixture(case)
    team["critique"].output["approved"] = False
    judge = AsyncMock()
    monkeypatch.setattr("evals.team.judge", judge)
    row = asyncio.run(evaluate_team(case, team, live=False, grader=object()))
    assert "rejected:critique" in row["issues"] and "review_incomplete" in row["issues"]
    assert len(row["calls"]) == 5
    judge.assert_not_awaited()


@pytest.mark.parametrize(
    "case", [c for c in CASES_TO_TEST if needs_panel(c.expect)], ids=lambda c: c.id
)
def test_judge_receives_facts_not_gold_labels(monkeypatch, case):
    judge = AsyncMock(
        return_value={
            "grounding": 2,
            "clarity": 2,
            "actionability": 1,
            "tokens": 16,
            "model_version": "fictional",
        }
    )
    monkeypatch.setattr("evals.team.judge", judge)
    row = asyncio.run(evaluate_team(case, fixture(case), live=False, grader=object()))
    judge.assert_awaited_once()
    assert row["judge"]["grounding"] == 2
    _, question, facts = judge.await_args.args
    assert question == case.prompt and facts["review"] == "complete"
    assert "evidence" in facts and not set(facts).intersection({"expect", "contains", "setup"})
    source = facts["evidence"]
    assert source["as_of"] == AS_OF.isoformat()
    assert source["applicant"]["name"] == APPLICANTS[facts["applicant_id"]].name
    ids = (
        {facts["grant_id"]}
        if facts["action"] == "why"
        else set(facts["ranked"]) | set(facts["excluded"])
    )
    assert set(source["grants"]) == ids
    for key in ids:
        record = source["grants"][key]
        grant = GRANTS[key]
        assert record["title"] == grant.title and record["deadline"] == grant.deadline.isoformat()
        assert record["evidence"] == grant.evidence
        assert (record["minimum"], record["maximum"]) == (grant.minimum, grant.maximum)
    if case.id == "spark-budget-tradeoff":
        assert source["grants"]["G04"]["deadline"] == "2030-07-01"
    # Exercise the same JSON serialization used by the judge.
    assert not any(key in json.dumps(source) for key in ("card_id", "golden", "selected"))


def test_incorrect_model_is_not_valid_live_evidence():
    case = CASES_TO_TEST[0]
    events = []

    async def capture():
        async with Conversation(team=fixture(case), trace=events.append) as chat:
            reply = await chat.send(case.prompt)
            return chat.last_calls, reply

    calls, reply = asyncio.run(capture())
    for event in events:
        if event.get("origin") == "model":
            event.update(requested_model="gemini-test", model_version="gemini-test-001", tokens=5)
    assert not team_checks(case, calls, events, reply, True, live=True)
    next(e for e in events if e["agent"] == "strategy")["model_version"] = "gemini-test-lite"
    assert team_checks(case, calls, events, reply, True, live=True) == [
        "provider_mismatch:strategy"
    ]


def test_panel_rejects_extra_claims_and_corrupted_deadlines():
    case = CASES_TO_TEST[0]
    events = []

    async def capture():
        async with Conversation(team=fixture(case), trace=events.append) as chat:
            answer = await chat.send(case.prompt)
            return chat.last_calls, answer

    calls, answer = asyncio.run(capture())

    def issues(text):
        return team_checks(case, calls, events, {**answer, "text": text}, True, live=False)

    text = answer["text"]
    assert not issues(text)
    assert "brief_mismatch" in issues(text.replace("2030-07-01", "2030-07-02"))
    assert "panel_length" in issues(text + "\nStrategy: The funding is guaranteed.")
    assert issues(text + " An unsupported claim.")
    # Presentation order remains flexible.
    brief, panel = text.split("\n\n")
    assert not issues(brief + "\n\n" + "\n".join(reversed(panel.splitlines())))
