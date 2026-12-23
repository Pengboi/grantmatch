"""Unit tests for grantmatch.catalog and grantmatch.scoring."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, timedelta

import pytest

from grantmatch.catalog import APPLICANTS, AS_OF, GRANTS, Grant
from grantmatch.scoring import (
    BASE_ELIGIBLE_SCORE,
    MAX_AMOUNT,
    MIN_AMOUNT,
    TAG_MATCH_POINTS,
    Decision,
    assess,
    rank,
)


def test_catalog_keys_and_invariants() -> None:
    assert set(APPLICANTS.keys()) == {"spark", "moss", "tide"}
    assert set(GRANTS.keys()) == {f"G0{i}" for i in range(1, 9)}
    assert AS_OF == date(2030, 4, 1)

    for key, applicant in APPLICANTS.items():
        assert applicant.id == key
    for key, grant in GRANTS.items():
        assert grant.id == key
        assert MIN_AMOUNT <= grant.minimum <= grant.maximum < MAX_AMOUNT


def test_dataclasses_are_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        APPLICANTS["spark"].name = "Other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        GRANTS["G01"].maximum = 99_999  # type: ignore[misc]

    decision = assess(APPLICANTS["spark"], GRANTS["G01"], 12_000)
    with pytest.raises(FrozenInstanceError):
        decision.score = 999  # type: ignore[misc]


def test_spark_at_12000_contract() -> None:
    decisions = rank(APPLICANTS["spark"], 12_000)
    assert len(decisions) == len(GRANTS)

    eligible = [d for d in decisions if d.eligible]
    assert eligible[0].grant_id == "G01"
    assert len(eligible) >= 2
    assert any(d.grant_id == "G04" for d in eligible)

    by_id = {d.grant_id: d for d in decisions}

    g02 = by_id["G02"]
    assert not g02.eligible
    assert g02.score == 0
    assert len(g02.reasons) == 1
    assert "$8,000" in g02.reasons[0]

    g03 = by_id["G03"]
    assert not g03.eligible
    assert g03.score == 0
    assert len(g03.reasons) == 1
    assert "deadline" in g03.reasons[0].lower()


def test_spark_at_8000_contract() -> None:
    decisions = rank(APPLICANTS["spark"], 8_000)
    eligible = [d for d in decisions if d.eligible]

    assert eligible[0].grant_id == "G02"
    assert eligible[1].grant_id == "G01"
    assert eligible[0].score > eligible[1].score


def test_all_applicants_have_match_at_8000() -> None:
    for applicant_id, applicant in APPLICANTS.items():
        decisions = rank(applicant, 8_000)
        eligible = [d for d in decisions if d.eligible]
        assert eligible, f"Expected at least one eligible grant for {applicant_id}"


def test_zero_matches_at_one_million_for_all_applicants() -> None:
    for applicant in APPLICANTS.values():
        decisions = rank(applicant, 1_000_000)
        assert len(decisions) == len(GRANTS)
        assert all(not d.eligible for d in decisions)
        assert all(d.score == 0 for d in decisions)


def test_inclusive_deadline_boundary() -> None:
    tide = APPLICANTS["tide"]
    g06 = GRANTS["G06"]
    assert g06.deadline == AS_OF

    decision_on_as_of = assess(tide, g06, 8_000)
    assert decision_on_as_of.eligible
    assert decision_on_as_of.score == BASE_ELIGIBLE_SCORE + 4 * TAG_MATCH_POINTS

    expired_grant = Grant(
        id="GX1",
        title="Day Before Close",
        regions=("coast",),
        kinds=("school",),
        minimum=1_000,
        maximum=20_000,
        deadline=AS_OF - timedelta(days=1),
        tags=tide.tags,
        evidence="Summary sheet.",
    )
    decision_expired = assess(tide, expired_grant, 8_000)
    assert not decision_expired.eligible
    assert decision_expired.score == 0
    assert len(decision_expired.reasons) == 1
    assert "deadline" in decision_expired.reasons[0].lower()


def test_budget_boundaries_and_dollar_limit_reasons() -> None:
    spark = APPLICANTS["spark"]
    g02 = GRANTS["G02"]

    at_min = assess(spark, g02, g02.minimum)
    assert at_min.eligible
    at_max = assess(spark, g02, g02.maximum)
    assert at_max.eligible

    below_min = assess(spark, g02, g02.minimum - 1)
    assert not below_min.eligible
    assert below_min.score == 0
    assert f"${g02.minimum:,}" in below_min.reasons[0]

    above_max = assess(spark, g02, g02.maximum + 1)
    assert not above_max.eligible
    assert above_max.score == 0
    assert f"${g02.maximum:,}" in above_max.reasons[0]


def test_scoring_never_compensates_for_exclusions() -> None:
    spark = APPLICANTS["spark"]
    heavy_overlap_excluded = Grant(
        id="GX2",
        title="Mismatch Grant",
        regions=("west",),
        kinds=("school",),
        minimum=20_000,
        maximum=50_000,
        deadline=AS_OF - timedelta(days=5),
        tags=spark.tags,
        evidence="Checklist.",
    )
    decision = assess(spark, heavy_overlap_excluded, 10_000)
    assert decision.overlap == tuple(sorted(spark.tags))
    assert not decision.eligible
    assert decision.score == 0
    assert len(decision.reasons) == 4


def test_zero_overlap_eligible_gets_base_score() -> None:
    decision = assess(APPLICANTS["moss"], GRANTS["G04"], 8_000)
    assert decision.eligible
    assert decision.overlap == ()
    assert decision.score == BASE_ELIGIBLE_SCORE


def test_rank_ordering_and_deadline_tie_breaker() -> None:
    # For tide at $8,000, G07 (2030-06-01) and G04 (2030-07-01) both match 1 tag.
    decisions = rank(APPLICANTS["tide"], 8_000)
    eligible = [d for d in decisions if d.eligible]
    assert [d.grant_id for d in eligible] == ["G06", "G07", "G04"]
    assert eligible[1].score == eligible[2].score
    assert GRANTS["G07"].deadline < GRANTS["G04"].deadline

    # Eligible decisions always precede ineligible decisions.
    eligible_flags = [d.eligible for d in decisions]
    assert eligible_flags == sorted(eligible_flags, reverse=True)

    # Ineligible decisions are sorted by deadline asc then grant_id asc.
    ineligible = [d for d in decisions if not d.eligible]
    ineligible_keys = [(GRANTS[d.grant_id].deadline, d.grant_id) for d in ineligible]
    assert ineligible_keys == sorted(ineligible_keys)

    # Deterministic across repeated invocations.
    assert rank(APPLICANTS["tide"], 8_000) == decisions


@pytest.mark.parametrize("bad_amount", [True, False, 100.0, "100", None])
def test_amount_type_validation(bad_amount: object) -> None:
    spark = APPLICANTS["spark"]
    with pytest.raises(TypeError):
        assess(spark, GRANTS["G01"], bad_amount)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        rank(spark, bad_amount)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_amount", [0, -1, -50_000, 1_000_001])
def test_amount_range_validation(bad_amount: int) -> None:
    spark = APPLICANTS["spark"]
    with pytest.raises(ValueError):
        assess(spark, GRANTS["G01"], bad_amount)
    with pytest.raises(ValueError):
        rank(spark, bad_amount)


def test_amount_extreme_valid_bounds() -> None:
    spark = APPLICANTS["spark"]
    low = rank(spark, MIN_AMOUNT)
    high = rank(spark, MAX_AMOUNT)
    assert len(low) == len(GRANTS)
    assert len(high) == len(GRANTS)
    assert isinstance(low[0], Decision)
