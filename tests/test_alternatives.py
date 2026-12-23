"""Cross-check suggestions against an independent search of every interval boundary."""

import pytest

from grantmatch.catalog import APPLICANTS, GRANTS
from grantmatch.scoring import assess, budget_alternative, rank


@pytest.mark.parametrize("key", APPLICANTS)
def test_smallest_improving_change(key):
    applicant = APPLICANTS[key]
    boundaries = {n for g in GRANTS.values() for n in (g.minimum, g.maximum)}
    for amount in {1, 1_000_000, *(n + offset for n in boundaries for offset in [-1, 0, 1])}:
        decisions = rank(applicant, amount)
        alternative = budget_alternative(applicant, amount, decisions)
        improving = [
            abs(proposed - amount)
            for proposed in boundaries
            if rank(applicant, proposed)[0].score > decisions[0].score
        ]
        if not improving:
            assert alternative is None
            continue
        assert abs(alternative["delta"]) == min(improving)
        assert amount + alternative["delta"] == alternative["amount"]
        revised = assess(applicant, GRANTS[alternative["grant_id"]], alternative["amount"])
        assert revised.eligible and revised.score == alternative["score"] > decisions[0].score
