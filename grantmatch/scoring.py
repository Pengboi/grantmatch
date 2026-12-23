"""Deterministic eligibility screening and scoring for grant matching.

Scoring rule:
1. Hard eligibility gates are checked first (inclusive close against ``AS_OF``,
   region, applicant kind, minimum amount, and maximum amount).
2. If any gate fails, the grant is excluded with ``score = 0`` and every failing
   gate is recorded in ``reasons``. Tag overlap never compensates for an
   exclusion.
3. If all gates pass, ``score = BASE_ELIGIBLE_SCORE + TAG_MATCH_POINTS * len(overlap)``
   where ``BASE_ELIGIBLE_SCORE = 40`` and ``TAG_MATCH_POINTS = 15``.
4. ``rank`` returns all catalog grants ordered by eligibility (eligible first),
   then ``score`` descending, then ``deadline`` ascending, then ``grant_id``
   ascending.
"""

from __future__ import annotations

from dataclasses import dataclass

from grantmatch.catalog import AS_OF, GRANTS, Applicant, Grant

MIN_AMOUNT: int = 1
MAX_AMOUNT: int = 1_000_000
BASE_ELIGIBLE_SCORE: int = 40
TAG_MATCH_POINTS: int = 15


@dataclass(frozen=True)
class Decision:
    """Result of assessing one applicant against one grant for a target amount."""

    grant_id: str
    score: int
    reasons: tuple[str, ...]
    overlap: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        """Return True when the grant passed all eligibility gates."""
        return self.score > 0


def _validate_amount(amount: int) -> None:
    """Validate that ``amount`` is a whole-dollar int in ``1..1_000_000``."""
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise TypeError("amount must be an int, not bool or other type")
    if not (MIN_AMOUNT <= amount <= MAX_AMOUNT):
        raise ValueError(f"amount must be between {MIN_AMOUNT} and {MAX_AMOUNT}, got {amount}")


def assess(applicant: Applicant, grant: Grant, amount: int) -> Decision:
    """Evaluate a single ``(applicant, grant, amount)`` combination.

    Args:
        applicant: Organization requesting funding.
        grant: Grant program to evaluate against.
        amount: Requested whole-dollar funding amount in ``1..1_000_000``.

    Returns:
        A frozen ``Decision`` with ``score == 0`` if excluded, or a positive
        score based on base eligibility plus tag overlap if eligible.
    """
    _validate_amount(amount)

    overlap = tuple(sorted(set(applicant.tags) & set(grant.tags)))
    exclusions: list[str] = []

    if grant.deadline < AS_OF:
        exclusions.append(
            f"Excluded: deadline {grant.deadline.isoformat()} passed before {AS_OF.isoformat()}."
        )
    if applicant.region not in grant.regions:
        allowed_regions = ", ".join(grant.regions)
        exclusions.append(
            f"Excluded: region '{applicant.region}' not in allowed regions ({allowed_regions})."
        )
    if applicant.kind not in grant.kinds:
        allowed_kinds = ", ".join(grant.kinds)
        exclusions.append(
            f"Excluded: kind '{applicant.kind}' not in allowed kinds ({allowed_kinds})."
        )
    if amount < grant.minimum:
        exclusions.append(f"Excluded: requested ${amount:,} is below minimum ${grant.minimum:,}.")
    if amount > grant.maximum:
        exclusions.append(f"Excluded: requested ${amount:,} exceeds maximum ${grant.maximum:,}.")

    if exclusions:
        return Decision(
            grant_id=grant.id,
            score=0,
            reasons=tuple(exclusions),
            overlap=overlap,
        )

    tag_bonus = TAG_MATCH_POINTS * len(overlap)
    score = BASE_ELIGIBLE_SCORE + tag_bonus
    reasons: list[str] = [
        f"Eligible: region '{applicant.region}' and kind '{applicant.kind}' match.",
        f"Amount ${amount:,} is within ${grant.minimum:,}..${grant.maximum:,}.",
        f"Deadline {grant.deadline.isoformat()} is open as of {AS_OF.isoformat()}.",
    ]
    if overlap:
        reasons.append(f"Matched {len(overlap)} tag(s): {', '.join(overlap)} (+{tag_bonus}).")
    else:
        reasons.append("No tag overlap (base eligibility score only).")

    return Decision(
        grant_id=grant.id,
        score=score,
        reasons=tuple(reasons),
        overlap=overlap,
    )


def budget_alternative(applicant: Applicant, amount: int, decisions: list[Decision]) -> dict | None:
    """Find the smallest budget-only change that beats the best currently eligible fit.

    Clamp the amount to each excluded interval, then recheck *every* eligibility
    rule. Never suggest a budget adjustment for an expired or out-of-region bid.
    """
    best = max((d.score for d in decisions), default=0)
    candidates = []
    for decision in decisions:
        if decision.eligible:
            continue
        grant = GRANTS[decision.grant_id]
        target = min(max(amount, grant.minimum), grant.maximum)
        if target == amount:
            continue
        revised = assess(applicant, grant, target)
        if revised.score > best:
            candidates.append(
                (abs(amount - target), -revised.score, grant.deadline, grant.id, target)
            )
    if not candidates:
        return None
    _, negative_score, _, grant_id, target = min(candidates)
    return {
        "grant_id": grant_id,
        "amount": target,
        "score": -negative_score,
        "delta": target - amount,
    }


def rank(applicant: Applicant, amount: int) -> list[Decision]:
    """Assess and rank all catalog grants for ``applicant`` at ``amount``.

    Returns decisions for every grant in ``GRANTS`` (both eligible and
    excluded), sorted with eligible grants first, then by ``score`` descending,
    then ``deadline`` ascending, then ``grant_id`` ascending.
    """
    _validate_amount(amount)

    decisions = [assess(applicant, grant, amount) for grant in GRANTS.values()]
    decisions.sort(
        key=lambda d: (
            not d.eligible,
            -d.score,
            GRANTS[d.grant_id].deadline,
            d.grant_id,
        )
    )
    return decisions
