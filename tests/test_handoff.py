"""Panel handoffs use only synthetic tool facts and canonical evidence cards."""

import json

import pytest

from grantmatch.handoff import instruction, payload, render_panel, schema, validate

CARDS = {
    "discovery": {"d1": "G01 ranks first.", "d2": "G04 ranks second."},
    "eligibility": {"e1": "G01 accepts $12,000."},
    "strategy": {"s1": "Prepare the instructor roster."},
    "critique": {"c1": "Check the deadline."},
}
PICKS = {
    "discovery": {"card_id": "d1"},
    "eligibility": {"card_id": "e1"},
    "strategy": {"card_id": "s1"},
    "critique": {"card_id": "c1", "approved": True},
}
ORDER = ["strategy", "discovery", "critique", "eligibility"]


def test_panel_round_trip():
    decisions = {}
    for role, expected in {**PICKS, "report": {"order": ORDER}}.items():
        contract = schema(role, CARDS, decisions)
        assert contract["additionalProperties"] is False
        assert set(contract["required"]) == contract["properties"].keys() == expected.keys()
        props = contract["properties"]
        if role == "report":
            assert set(props["order"]["items"]["enum"]) == CARDS.keys()
            assert props["order"]["minItems"] == props["order"]["maxItems"] == 4
        else:
            assert props["card_id"]["enum"] == list(CARDS[role])
            if role == "critique":
                assert props["approved"] == {"type": "boolean"}
        decisions[role] = validate(role, json.dumps(expected), CARDS, decisions)
        assert decisions[role] == expected
    assert len({instruction(role) for role in decisions}) == 5
    assert render_panel(CARDS, decisions).splitlines() == [
        "Strategy: Prepare the instructor roster.",
        "Discovery: G01 ranks first.",
        "Critique: Check the deadline.",
        "Eligibility: G01 accepts $12,000.",
    ]


def test_only_relevant_evidence_is_shared():
    facts = {"action": "why", "applicant_id": "spark", "amount": 12000, "grant_id": "G01"}
    screen = {**facts, "message": "omit", "prompt": "omit", "ranked": ["omit"], "score": True}
    assert payload("discovery", CARDS, PICKS, screen) == {
        "screen": facts,
        "cards": CARDS["discovery"],
    }
    for role in ("eligibility", "strategy", "critique", "report"):
        data = payload(role, CARDS, PICKS, screen)
        assert data["screen"] == facts
        assert data.get("cards") == CARDS.get(role)
        prior = list(CARDS)[: [*CARDS, "report"].index(role)]
        assert list(data["selected"]) == prior
        for name in prior:
            pick = PICKS[name]
            assert data["selected"][name] == {**pick, "statement": CARDS[name][pick["card_id"]]}
        assert "G04" not in json.dumps(data)


@pytest.mark.parametrize(
    ("role", "raw"),
    [
        ("unknown", '{"card_id":"d1"}'),
        ("discovery", '```json\n{"card_id":"d1"}\n```'),
        ("discovery", '{"card_id":"d1"} more'),
        ("discovery", '{"card_id":"d1","card_id":"d2"}'),
        ("discovery", '{"card_id":"e1"}'),
        ("discovery", '{"card_id":["d1"]}'),
        ("discovery", '{"card_id":"d1","text":"extra"}'),
        ("discovery", '"d1"'),
        ("discovery", "[" * 2000 + "]" * 2000),
        ("critique", '{"card_id":"c1"}'),
        ("critique", '{"card_id":"c1","approved":false}'),
        ("critique", '{"card_id":"c1","approved":1}'),
        ("critique", '{"card_id":"c1","approved":"true"}'),
        ("critique", '{"card_id":"c1","approved":true,"approved":true}'),
        ("report", json.dumps({"order": ORDER, "summary": "extra"})),
        ("report", json.dumps({"order": ORDER[:-1]})),
        ("report", json.dumps({"order": ORDER + ["strategy"]})),
        ("report", json.dumps({"order": [*ORDER[:-1], "strategy"]})),
        ("report", json.dumps({"order": [*ORDER[:-1], []]})),
    ],
)
def test_rejects_invalid_or_denied_responses(role, raw):
    with pytest.raises(ValueError):
        validate(role, raw, CARDS, PICKS)


def test_critic_can_check_alternative_and_scores_without_receiving_free_text():
    from grantmatch.tools import explore_grants

    screen = explore_grants("spark", 12000)
    screen["alternative"]["comment"] = "NEVER_FORWARD"
    screen["excluded"]["G02"].append("NEVER_FORWARD")
    facts = payload("critique", CARDS, PICKS, screen)["screen"]
    assert facts["alternative"] == {"grant_id": "G02", "amount": 8000, "delta": -4000, "score": 100}
    assert facts["as_of"] == screen["as_of"] and facts["scores"] == screen["scores"]
    assert "G02" in facts["excluded"]
    assert "NEVER_FORWARD" not in json.dumps(facts)


def test_rejected_critique_cannot_reach_report_or_panel():
    rejected = {**PICKS, "critique": {"card_id": "c1", "approved": False}}
    with pytest.raises(ValueError):
        payload("report", CARDS, rejected, {})
    with pytest.raises(ValueError):
        render_panel(CARDS, {**rejected, "report": {"order": ORDER}})
