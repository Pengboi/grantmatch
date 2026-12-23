"""Build applicant-facing briefs solely from tool facts and the fictional catalog."""

from .catalog import APPLICANTS, AS_OF, GRANTS


def _names(ids: list[str]) -> str:
    return ", ".join(ids) or "none"


def render(result: dict) -> str:
    if "message" in result:
        return result["message"]
    action = result["action"]
    if action in ("saved", "save"):
        return "Shortlist: " + (
            "; ".join(f"{g} · {GRANTS[g].title}" for g in result["saved"]) or "empty"
        )
    if action == "recall":
        if not result["notes"]:
            return (
                f"Nothing remembered matches “{result['query']}”. "
                "Decisions are remembered after a match or a save."
            )
        lines = [f"Remembered decisions for “{result['query']}”:"]
        for position, note in enumerate(result["notes"], 1):
            if note["session"] == result["current_session"]:
                where = "this session"
            else:
                where = f"session {note['session']}" if note["session"] else "an earlier session"
            lines.append(f"{position}. {note['text']} ({where})")
        return "\n".join(lines)
    applicant = APPLICANTS[result["applicant_id"]]
    budget = result["amount"]
    if action == "why":
        g = GRANTS[result["grant_id"]]
        verdict = "eligible" if result["eligible"] else "not eligible"
        lines = [
            f"{g.id} · {g.title} — {verdict} for {applicant.name} at ${budget:,}.",
            f"Range ${g.minimum:,}–${g.maximum:,} · closes {g.deadline} · as of {AS_OF}.",
        ]
        if result["eligible"]:
            lines.extend(
                [
                    f"Fit {result['score']}/100 · shared themes: {_names(result['overlap'])}.",
                    f"Prepare: {g.evidence}",
                ]
            )
        else:
            lines.extend(f"• {reason}" for reason in result["reasons"])
            if change := result["alternative"]:
                lines.append(f"Test the closest eligible budget: what if {change['amount']}")
        return "\n".join(lines)

    lines = [f"{applicant.name} · ${budget:,} · as of {AS_OF}"]
    if action == "what_if":
        lines.append(
            f"Preview only. Current request: ${result['baseline']:,}. "
            f"Gained: {_names(result['gained'])}. Lost: {_names(result['lost'])}."
        )
    elif action == "explore":
        lines.append("Exploration only. Your active request and shortlist have not changed.")
    elif result["removed"]:
        lines.append("Removed from shortlist after the change: " + _names(result["removed"]))
    for position, key in enumerate(result["ranked"], 1):
        g = GRANTS[key]
        lines.append(
            f"{position}. {key} · {g.title} · fit {result['scores'][key]}/100 · closes {g.deadline}"
        )
    if result["ranked"]:
        best = GRANTS[result["ranked"][0]]
        lines.append(f"Next step for {best.id}: {best.evidence}")
    else:
        lines.append("No eligible grants. Do not bid at this budget.")
    excluded = list(result["excluded"])
    lines.append(f"Excluded: {_names(excluded)}.")
    if action in ("what_if", "explore"):
        if result["ranked"]:
            lines.append(f"To make this your active request: match {applicant.id} {budget}")
        elif change := result["alternative"]:
            lines.append(
                f"The nearest eligible amount for {change['grant_id']} is ${change['amount']:,}."
            )
    elif change := result["alternative"]:
        lines.append(
            f"If your budget is flexible, {change['grant_id']} would score "
            f"{change['score']}/100 at ${change['amount']:,}. Try: what if {change['amount']}"
        )
    elif excluded:
        lines.append(f"For a reason, ask: why {excluded[0]}")
    return "\n".join(lines)
