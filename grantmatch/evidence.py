"""Candidate evidence cards for read-only grant screening results.

Turns validated read-only tool payloads (``explore``, ``what_if``, ``why``)
into four specialist role buckets (``discovery``, ``eligibility``,
``strategy``, ``critique``) of stable card IDs mapped to standalone,
applicant-facing sentences grounded strictly in the catalog and tool result.
"""

from __future__ import annotations

from .catalog import APPLICANTS, AS_OF, GRANTS, Applicant, Grant

ROLES: tuple[str, ...] = ("discovery", "eligibility", "strategy", "critique")
READ_ONLY_ACTIONS: frozenset[str] = frozenset({"explore", "what_if", "why"})
VALID_STATUSES: frozenset[str] = frozenset({"ok", "no_match"})


def _label(grant_id: str) -> str:
    return f"{grant_id} ({GRANTS[grant_id].title})"


def _labels(grant_ids: list[str]) -> str:
    return ", ".join(_label(gid) for gid in grant_ids) or "none"


def _validate(result: dict) -> tuple[str, str, Applicant, int]:
    if not isinstance(result, dict):
        raise TypeError("result must be a dict")
    action, status = result.get("action"), result.get("status")
    if action not in READ_ONLY_ACTIONS:
        raise ValueError(f"Unsupported action for evidence cards: {action!r}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported status for evidence cards: {status!r}")
    applicant_id, amount = result.get("applicant_id"), result.get("amount")
    if applicant_id not in APPLICANTS:
        raise ValueError(f"Unknown applicant_id: {applicant_id!r}")
    if type(amount) is not int:
        raise ValueError(f"Invalid amount in tool result: {amount!r}")
    return action, status, APPLICANTS[applicant_id], amount


def _alt_step(alt: dict, app: Applicant, baseline: int | None) -> str:
    label = _label(alt["grant_id"])
    if alt["amount"] == baseline:
        return (
            f"Keep the active request at ${baseline:,} to retain eligibility for {label} "
            f"(fit {alt['score']}/100). No change is needed."
        )
    direction = "Reducing" if alt["delta"] < 0 else "Increasing"
    next_step = (
        f"Preview it with 'what if {alt['amount']}'."
        if baseline is not None
        else f"If the scope fits, use 'match {app.id} {alt['amount']}' to change the active request."
    )
    return (
        f"{direction} the request by ${abs(alt['delta']):,} to ${alt['amount']:,} would make "
        f"{label} eligible, with a projected fit of {alt['score']}/100. {next_step}"
    )


def _why_cards(result: dict, app: Applicant, amount: int) -> dict[str, dict[str, str]]:
    grant_id = result.get("grant_id")
    if grant_id not in GRANTS:
        raise ValueError(f"Unknown grant_id: {grant_id!r}")
    g: Grant = GRANTS[grant_id]
    slug, lbl, as_of = g.id.lower(), _label(g.id), AS_OF.isoformat()
    overlap: list[str] = list(result.get("overlap", []))
    alt: dict | None = result.get("alternative")
    disc, elig, strat, crit = {}, {}, {}, {}

    if result["eligible"]:
        score = int(result["score"])
        disc[f"disc_fit_{slug}"] = (
            f"{lbl} is eligible for {app.name} at ${amount:,} (fit {score}/100)."
        )
        disc[f"disc_themes_{slug}"] = (
            f"{lbl} aligns with {app.name} on {len(overlap)} shared theme(s): {', '.join(overlap)}."
            if overlap
            else f"{lbl} meets baseline eligibility for {app.name} with no shared thematic tags (grant themes: {', '.join(g.tags)})."
        )
        disc[f"disc_evidence_{slug}"] = f"{lbl} requires supporting materials: {g.evidence}"

        elig[f"elig_gates_{slug}"] = (
            f"{lbl} passes all eligibility gates for {app.name} ({app.region} {app.kind}) as of {as_of}."
        )
        elig[f"elig_terms_{slug}"] = (
            f"Requested ${amount:,} fits {lbl}'s ${g.minimum:,}–${g.maximum:,} range; "
            f"closes {g.deadline.isoformat()} (inclusive as of {as_of})."
        )

        strat[f"strat_prepare_{slug}"] = f"Prepare required documentation for {lbl}: {g.evidence}"
        strat[f"strat_save_{slug}"] = (
            f"If {lbl} fits your timeline, shortlist it with 'save {g.id}' (saving does not submit an application)."
        )
        if uncovered := [t for t in g.tags if t not in overlap]:
            strat[f"strat_narrative_{slug}"] = (
                f"Address {lbl}'s additional theme(s) ({', '.join(uncovered)}) in your proposal."
            )

        crit[f"crit_award_risk_{slug}"] = (
            f"Eligibility for {lbl} does not guarantee an award; weigh staff capacity before the {g.deadline.isoformat()} deadline."
        )
        crit[f"crit_evidence_{slug}"] = (
            f"Confirm {app.name} can assemble {lbl} materials in time: {g.evidence}"
        )
        if g.deadline == AS_OF:
            crit[f"crit_same_day_{slug}"] = (
                f"{lbl} closes on {g.deadline.isoformat()} (today as of {as_of}), leaving no buffer for late revisions."
            )
        elif not overlap:
            crit[f"crit_low_overlap_{slug}"] = (
                f"{lbl} has zero shared tags with {app.name} (fit {score}/100), so thematic alignment may be weaker."
            )
        elif amount in (g.minimum, g.maximum):
            crit[f"crit_budget_edge_{slug}"] = (
                f"Requested ${amount:,} sits on {lbl}'s ${g.minimum:,}–${g.maximum:,} boundary, leaving no budget margin."
            )
    else:
        disc[f"disc_ineligible_{slug}"] = (
            f"{lbl} is not eligible for {app.name} at ${amount:,} (score 0/100)."
        )
        disc[f"disc_themes_{slug}"] = (
            f"Although {lbl} shares {len(overlap)} theme(s) ({', '.join(overlap)}) with {app.name}, thematic fit cannot override failed gates."
            if overlap
            else f"{lbl} focuses on {', '.join(g.tags)} and shares no thematic tags with {app.name}."
        )
        for idx, reason in enumerate(result.get("reasons", []), 1):
            elig[f"elig_reason_{slug}_{idx}"] = f"{lbl}: {reason}"
        elig[f"elig_terms_{slug}"] = (
            f"{lbl} requires ${g.minimum:,}–${g.maximum:,}, regions ({', '.join(g.regions)}), "
            f"kinds ({', '.join(g.kinds)}), closing {g.deadline.isoformat()} (as of {as_of})."
        )

        strat[f"strat_hold_{slug}"] = (
            f"Do not pursue or shortlist {lbl} at ${amount:,} while eligibility gates fail."
        )
        if alt:
            strat[f"strat_rebudget_{slug}"] = (
                f"If scope can shift to ${alt['amount']:,} ({alt['delta']:+,} from ${amount:,}), "
                f"test {lbl} with 'what if {alt['amount']}' (projected fit {alt['score']}/100)."
            )
            strat[f"strat_prep_alt_{slug}"] = (
                f"Only if you adjust to ${alt['amount']:,}, confirm you can supply {lbl} evidence: {g.evidence}"
            )
        else:
            strat[f"strat_skip_{slug}"] = (
                f"Pass on {lbl} for this request; changing the dollar amount alone will not resolve its non-budget exclusion."
            )

        crit[f"crit_hard_gates_{slug}"] = (
            f"Eligibility gates on {lbl} are strict; thematic overlap cannot compensate for an exclusion."
        )
        if g.deadline < AS_OF:
            crit[f"crit_closed_{slug}"] = (
                f"{lbl} closed on {g.deadline.isoformat()} before {as_of}, so submissions are no longer accepted."
            )
        if alt:
            crit[f"crit_scope_shift_{slug}"] = (
                f"Moving from ${amount:,} to ${alt['amount']:,} for {lbl} changes funding by "
                f"${abs(alt['delta']):,} and may require scaling project deliverables."
            )
        else:
            crit[f"crit_sunk_effort_{slug}"] = (
                f"Preparing materials for {lbl} risks wasted effort while the grant remains ineligible. Required: {g.evidence}"
            )

    return {"discovery": disc, "eligibility": elig, "strategy": strat, "critique": crit}


def _screen_cards(
    result: dict, action: str, status: str, app: Applicant, amount: int
) -> dict[str, dict[str, str]]:
    as_of = result.get("as_of") or AS_OF.isoformat()
    ranked: list[str] = list(result.get("ranked", []))
    scores: dict[str, int] = dict(result.get("scores", {}))
    excluded: dict[str, list[str]] = dict(result.get("excluded", {}))
    alt: dict | None = result.get("alternative")
    is_preview = action == "what_if"
    mode = "preview" if is_preview else "exploration"

    expired = [gid for gid in excluded if GRANTS[gid].deadline < AS_OF]
    budget_ex = [
        gid for gid in excluded if amount < GRANTS[gid].minimum or amount > GRANTS[gid].maximum
    ]
    cat_min = min(g.minimum for g in GRANTS.values())
    cat_max = max(g.maximum for g in GRANTS.values())

    disc, elig, strat = {}, {}, {}
    crit = {
        "crit_readonly": f"This {mode} is read-only; no shortlist entries or active budget settings were changed."
    }

    if status == "ok" and ranked:
        top = GRANTS[ranked[0]]
        slug, lbl = top.id.lower(), _label(top.id)

        disc[f"disc_top_{slug}"] = (
            f"Top match for {app.name} at ${amount:,} is {lbl} (fit {scores[top.id]}/100, closes {top.deadline.isoformat()})."
        )
        if len(ranked) > 1:
            others = ", ".join(f"{_label(gid)} ({scores[gid]}/100)" for gid in ranked[1:])
            disc["disc_others"] = f"Other eligible option(s) at ${amount:,}: {others}."
        disc["disc_themes"] = (
            f"{app.name} ({app.region} {app.kind}) matched {len(ranked)} of {len(GRANTS)} catalog grants using themes: {', '.join(app.tags)}."
        )

        elig["elig_summary"] = (
            f"{len(ranked)} grant(s) pass all gates for {app.name} at ${amount:,} as of {as_of}; {len(excluded)} grant(s) are excluded."
        )
        elig[f"elig_bounds_{slug}"] = (
            f"{lbl} accepts ${top.minimum:,}–${top.maximum:,}, allows {app.region} {app.kind} applicants, and closes {top.deadline.isoformat()}."
        )
        if alt:
            alt_g = GRANTS[alt["grant_id"]]
            elig[f"elig_budget_{alt_g.id.lower()}"] = (
                f"{_label(alt_g.id)} is excluded at ${amount:,} (range ${alt_g.minimum:,}–${alt_g.maximum:,}) but qualifies at ${alt['amount']:,}."
            )
        elif budget_ex:
            ex_g = GRANTS[budget_ex[0]]
            elig[f"elig_budget_{ex_g.id.lower()}"] = (
                f"{_label(ex_g.id)} excludes ${amount:,} because its range is ${ex_g.minimum:,}–${ex_g.maximum:,}."
            )

        strat[f"strat_prepare_{slug}"] = f"Prepare supporting evidence for {lbl}: {top.evidence}"
        strat["strat_commit"] = (
            f"Run 'match {app.id} {amount}' if you want to commit ${amount:,} as your active request for {app.name}."
        )
        if alt:
            strat[f"strat_alt_{alt['grant_id'].lower()}"] = _alt_step(
                alt, app, result.get("baseline")
            )
        elif len(ranked) > 1:
            backup = GRANTS[ranked[1]]
            strat[f"strat_backup_{backup.id.lower()}"] = (
                f"Keep {_label(backup.id)} as a backup option; it requires {backup.evidence}"
            )

        crit[f"crit_readiness_{slug}"] = (
            f"Eligibility for {lbl} does not guarantee an award. Check that {app.name} can prepare the following by {top.deadline.isoformat()}: {top.evidence}"
        )
        if top.deadline == AS_OF:
            crit[f"crit_same_day_{slug}"] = (
                f"{lbl} closes on {top.deadline.isoformat()} (today as of {as_of}), leaving zero buffer for delays."
            )
    else:
        disc["disc_no_match"] = (
            f"No catalog grants are eligible for {app.name} at ${amount:,} as of {as_of}; all {len(excluded)} grants are excluded."
        )
        disc["disc_profile"] = (
            f"{app.name} ({app.region} {app.kind}, themes: {', '.join(app.tags)}) has no qualifying program at ${amount:,}."
        )
        if alt and not is_preview:
            alt_g = GRANTS[alt["grant_id"]]
            disc[f"disc_nearest_{alt_g.id.lower()}"] = (
                f"The closest budget-reachable option for {app.name} is {_label(alt_g.id)}, scoring {alt['score']}/100 at ${alt['amount']:,}."
            )

        elig["elig_all_excluded"] = (
            f"All {len(excluded)} catalog grants failed at least one hard gate for {app.name} at ${amount:,} as of {as_of}."
        )
        if budget_ex:
            elig["elig_budget_range"] = (
                f"Catalog funding ranges span ${cat_min:,} to ${cat_max:,}; requested ${amount:,} falls outside budget limits on {len(budget_ex)} grant(s)."
            )
        if alt:
            alt_g = GRANTS[alt["grant_id"]]
            elig[f"elig_alt_{alt_g.id.lower()}"] = (
                f"{_label(alt_g.id)} passes region, kind, and deadline gates for {app.name} with funding limits of ${alt_g.minimum:,}–${alt_g.maximum:,}."
            )

        strat["strat_no_bid"] = (
            f"Do not submit an application at ${amount:,}; no catalog grant is eligible at this budget."
        )
        if alt:
            alt_g = GRANTS[alt["grant_id"]]
            strat[f"strat_alt_{alt_g.id.lower()}"] = _alt_step(alt, app, result.get("baseline"))
            strat[f"strat_evidence_{alt_g.id.lower()}"] = (
                f"Before revising scope toward ${alt['amount']:,}, confirm {app.name} can supply {_label(alt_g.id)} materials: {alt_g.evidence}"
            )
        else:
            strat["strat_rebudget"] = (
                f"Consider revising the requested amount within the ${cat_min:,}–${cat_max:,} catalog range before committing a budget."
            )

        crit["crit_hard_gates"] = (
            f"Applying for excluded grants at ${amount:,} will fail automatic screening regardless of thematic alignment."
        )

    if is_preview:
        disc["disc_delta"] = (
            f"Compared with the ${result['baseline']:,} baseline, previewing ${amount:,} "
            f"gains {_labels(result['gained'])} and loses {_labels(result['lost'])}."
        )
        if lost := result.get("lost"):
            if not ranked:
                strat["strat_keep_baseline"] = (
                    f"Keep your ${result['baseline']:,} baseline rather than committing ${amount:,}, which drops {_labels(lost)}."
                )
                crit["crit_lost_all"] = (
                    f"Previewing ${amount:,} eliminates all {len(lost)} grant(s) eligible at ${result['baseline']:,}: {_labels(lost)}."
                )
            else:
                crit["crit_lost"] = (
                    f"Moving from ${result['baseline']:,} to ${amount:,} drops previously eligible grant(s): {_labels(lost)}."
                )
    if alt:
        alt_g = GRANTS[alt["grant_id"]]
        crit[f"crit_gap_{alt_g.id.lower()}"] = (
            f"Before changing the budget for {_label(alt_g.id)}, check whether the "
            f"${abs(alt['delta']):,} difference would require a smaller scope or another funding source."
        )
    if expired:
        expired_text = ", ".join(
            f"{_label(gid)} (closed {GRANTS[gid].deadline.isoformat()})" for gid in expired
        )
        elig["elig_expired"] = f"Closed before {as_of}: {expired_text}."

    return {"discovery": disc, "eligibility": elig, "strategy": strat, "critique": crit}


def build_cards(result: dict) -> dict[str, dict[str, str]]:
    """Build role-keyed candidate evidence cards from a valid read-only tool result.

    Supports ``explore``, ``what_if``, and ``why`` payloads with status ``ok``
    or ``no_match``. Returns a mapping with exact keys ``discovery``,
    ``eligibility``, ``strategy``, and ``critique``.
    """
    action, status, app, amount = _validate(result)
    if action == "why":
        return _why_cards(result, app, amount)
    return _screen_cards(result, action, status, app, amount)
