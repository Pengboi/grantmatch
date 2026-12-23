"""Unit tests for grantmatch.evidence.build_cards."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from grantmatch.brief import render
from grantmatch.catalog import GRANTS
from grantmatch.evidence import ROLES, build_cards
from grantmatch.tools import explain_grant, explore_grants, find_grants, preview_budget

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _ctx(applicant_id: str | None = None, amount: int | None = None) -> SimpleNamespace:
    state: dict = {"saved": []}
    if applicant_id is not None:
        state["applicant_id"] = applicant_id
    if amount is not None:
        state["amount"] = amount
    return SimpleNamespace(state=state)


def _assert_card_invariants(cards: dict[str, dict[str, str]]) -> None:
    assert tuple(cards.keys()) == ROLES
    seen_ids: set[str] = set()
    for role in ROLES:
        bucket = cards[role]
        assert isinstance(bucket, dict)
        assert 1 <= len(bucket) <= 5, f"{role} has {len(bucket)} cards"
        for card_id, sentence in bucket.items():
            assert isinstance(card_id, str)
            assert SNAKE_CASE_RE.match(card_id), f"Not snake_case: {card_id!r}"
            assert len(card_id) < 40, f"Card ID too long ({len(card_id)}): {card_id!r}"
            assert card_id not in seen_ids, f"Duplicate card ID: {card_id!r}"
            seen_ids.add(card_id)
            assert isinstance(sentence, str) and sentence.strip() == sentence
            assert len(sentence) >= 20
            assert ". before" not in sentence and ".)" not in sentence


def _all_text(cards: dict[str, dict[str, str]]) -> str:
    return " ".join(text for bucket in cards.values() for text in bucket.values())


@pytest.mark.parametrize(
    "screen", [explore_grants("tide", 100001), preview_budget(1, _ctx("spark", 8000))]
)
def test_no_match_never_suggests_committing_a_failing_request(screen):
    brief = render(screen)
    assert "Do not bid" in brief and "active request:" not in brief
    assert f"${screen['alternative']['amount']:,}" in brief


def test_preview_suggests_keeping_a_better_active_budget():
    result = preview_budget(8001, _ctx("spark", 8000))
    step = build_cards(result)["strategy"]["strat_alt_g02"]
    assert "Keep" in step and "$8,000" in step and "what if" not in step


def test_explore_ok_spark_12000_no_session_commands() -> None:
    result = explore_grants("spark", 12_000)
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "G01" in cards["discovery"]["disc_top_g01"]
    assert GRANTS["G01"].title in cards["discovery"]["disc_top_g01"]
    assert "G02" in cards["eligibility"]["elig_budget_g02"]
    assert "$8,000" in cards["eligibility"]["elig_budget_g02"]
    assert "G03" in cards["eligibility"]["elig_expired"]
    assert GRANTS["G01"].evidence in cards["strategy"]["strat_prepare_g01"]
    assert "match spark 8000" in cards["strategy"]["strat_alt_g02"]
    assert "read-only" in cards["critique"]["crit_readonly"].lower()

    # explore must never assume a committed selection ('what if' or 'why').
    text = _all_text(cards).lower()
    assert "what if" not in text
    assert "'why " not in text


def test_what_if_ok_spark_8000_from_12000() -> None:
    result = preview_budget(8_000, _ctx("spark", 12_000))
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "G02" in cards["discovery"]["disc_top_g02"]
    assert "G02" in cards["discovery"]["disc_delta"]
    assert "$12,000" in cards["discovery"]["disc_delta"]
    assert "match spark 8000" in cards["strategy"]["strat_commit"]


def test_what_if_no_match_one_million_grounds_options() -> None:
    result = preview_budget(1_000_000, _ctx("spark", 12_000))
    assert result["status"] == "no_match"
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "no catalog grants" in cards["discovery"]["disc_no_match"].lower()
    assert "G01" in cards["discovery"]["disc_delta"]
    assert "do not submit" in cards["strategy"]["strat_no_bid"].lower()
    assert "what if 100000" in cards["strategy"]["strat_alt_g08"]
    assert "G08" in cards["strategy"]["strat_alt_g08"]
    assert "$12,000" in cards["strategy"]["strat_keep_baseline"]
    assert "G01" in cards["critique"]["crit_lost_all"]


def test_explore_no_match_one_million_all_applicants() -> None:
    for applicant_id in ("spark", "moss", "tide"):
        result = explore_grants(applicant_id, 1_000_000)
        assert result["status"] == "no_match"
        cards = build_cards(result)
        _assert_card_invariants(cards)

        strat_text = " ".join(cards["strategy"].values()).lower()
        assert "do not submit" in strat_text
        assert f"match {applicant_id} 100000" in strat_text
        assert "what if" not in _all_text(cards).lower()
        assert "'why " not in _all_text(cards).lower()


def test_explore_no_match_below_minimum_suggests_valid_alternative() -> None:
    result = explore_grants("spark", 1)
    assert result["status"] == "no_match"
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "match spark 2000" in cards["strategy"]["strat_alt_g02"]
    assert "G02" in cards["discovery"]["disc_nearest_g02"]
    assert "what if" not in _all_text(cards).lower()


def test_why_eligible_focuses_only_on_requested_grant() -> None:
    result = explain_grant("G01", _ctx("spark", 12_000))
    cards = build_cards(result)
    _assert_card_invariants(cards)

    text = _all_text(cards)
    assert "G01" in text
    assert GRANTS["G01"].evidence in cards["strategy"]["strat_prepare_g01"]
    for other_id, other_grant in GRANTS.items():
        if other_id != "G01":
            assert other_id not in text
            assert other_grant.title not in text


def test_why_same_day_deadline_flags_urgency() -> None:
    result = explain_grant("G06", _ctx("tide", 8_000))
    assert result["eligible"] is True
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "crit_same_day_g06" in cards["critique"]
    assert "2030-04-01" in cards["critique"]["crit_same_day_g06"]


def test_why_ineligible_budget_only_never_recommends_applying_now() -> None:
    result = explain_grant("G02", _ctx("spark", 12_000))
    assert result["eligible"] is False
    cards = build_cards(result)
    _assert_card_invariants(cards)

    text = _all_text(cards)
    for other_id in GRANTS:
        if other_id != "G02":
            assert other_id not in text

    assert "do not pursue" in cards["strategy"]["strat_hold_g02"].lower()
    assert "what if 8000" in cards["strategy"]["strat_rebudget_g02"]
    assert "$8,000" in cards["eligibility"]["elig_reason_g02_1"]
    assert "$4,000" in cards["critique"]["crit_scope_shift_g02"]


def test_why_expired_grant_never_suggests_rebudget() -> None:
    result = explain_grant("G03", _ctx("spark", 12_000))
    assert result["eligible"] is False
    assert result["alternative"] is None
    cards = build_cards(result)
    _assert_card_invariants(cards)

    text = _all_text(cards)
    for other_id in GRANTS:
        if other_id != "G03":
            assert other_id not in text

    assert "closed" in cards["critique"]["crit_closed_g03"].lower()
    assert "what if" not in " ".join(cards["strategy"].values()).lower()
    assert "do not pursue" in cards["strategy"]["strat_hold_g03"].lower()
    assert "pass on" in cards["strategy"]["strat_skip_g03"].lower()


def test_why_region_mismatch_never_suggests_rebudget() -> None:
    result = explain_grant("G05", _ctx("spark", 12_000))
    assert result["eligible"] is False
    assert result["alternative"] is None
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "region" in cards["eligibility"]["elig_reason_g05_1"].lower()
    assert "what if" not in " ".join(cards["strategy"].values()).lower()
    assert "crit_sunk_effort_g05" in cards["critique"]


def test_why_zero_overlap_eligible_notes_weak_alignment() -> None:
    result = explain_grant("G04", _ctx("moss", 8_000))
    assert result["eligible"] is True
    assert result["overlap"] == []
    cards = build_cards(result)
    _assert_card_invariants(cards)

    assert "no shared thematic tags" in cards["discovery"]["disc_themes_g04"].lower()
    assert "crit_low_overlap_g04" in cards["critique"]


def test_rejects_non_readonly_or_error_results() -> None:
    match_result = find_grants("spark", _ctx(), 12_000)
    with pytest.raises(ValueError):
        build_cards(match_result)

    invalid_explore = explore_grants("unknown", 12_000)
    with pytest.raises(ValueError):
        build_cards(invalid_explore)

    missing_why = explain_grant("G01", _ctx())
    with pytest.raises(ValueError):
        build_cards(missing_why)


def test_deterministic_output() -> None:
    result = explore_grants("tide", 8_000)
    assert build_cards(result) == build_cards(result)
