"""Small ADK tools. Only a committed match, a save or a reset changes the shortlist."""

from google.adk.tools import ToolContext

from .catalog import APPLICANTS, AS_OF, GRANTS
from .scoring import MAX_AMOUNT, MIN_AMOUNT, assess, budget_alternative, rank

START = "Start with “match spark 12000” to choose an applicant and budget."
BUDGET = "Use a whole-dollar amount from $1 through $1,000,000."


def problem(action: str, text: str, *, missing: bool = False) -> dict:
    return {"action": action, "status": "needs_input" if missing else "invalid", "message": text}


def _valid(amount: int) -> bool:
    return type(amount) is int and MIN_AMOUNT <= amount <= MAX_AMOUNT


def _screen(applicant_id: str, amount: int) -> dict:
    decisions = rank(APPLICANTS[applicant_id], amount)
    ranked = [d.grant_id for d in decisions if d.eligible]
    return {
        "applicant_id": applicant_id,
        "amount": amount,
        "as_of": AS_OF.isoformat(),
        "status": "ok" if ranked else "no_match",
        "ranked": ranked,
        "alternative": budget_alternative(APPLICANTS[applicant_id], amount, decisions),
        "scores": {d.grant_id: d.score for d in decisions if d.eligible},
        "excluded": {d.grant_id: list(d.reasons) for d in decisions if not d.eligible},
    }


def find_grants(applicant_id: str, tool_context: ToolContext, amount: int | None = None) -> dict:
    """Screen a fictional applicant and commit their budget. Missing amounts prompt a follow-up.

    Args:
        applicant_id: spark, moss or tide. Empty only when completing a pending request.
        amount: Requested whole dollars, inclusive range 1 to 1000000.
    """
    state = tool_context.state
    key = applicant_id or state.get("pending")
    if not key:
        return problem("match", START, missing=True)
    if key not in APPLICANTS:
        return problem("match", "Choose one of: spark, moss, tide.")
    if amount is None:
        state["pending"] = key
        return problem("match", f"How many whole dollars does {key} need? Try 12000.", missing=True)
    if not _valid(amount):
        return problem("match", BUDGET)
    result = _screen(key, amount)
    previous = state.get("saved", [])
    kept = [g for g in previous if g in result["ranked"] and state.get("applicant_id") == key]
    state["applicant_id"], state["amount"] = key, amount
    state["saved"], state["pending"] = kept, None
    return {
        "action": "match",
        **result,
        "saved": kept,
        "removed": [g for g in previous if g not in kept],
    }


def explore_grants(applicant_id: str, amount: int) -> dict:
    """Rank options for a named applicant without changing the current selection.

    Args:
        applicant_id: Explicitly named fictional applicant: spark, tide or moss.
        amount: Explicit requested whole dollars, inclusive range 1 to 1000000.
    """
    if applicant_id not in APPLICANTS or not _valid(amount):
        return problem("explore", "Choose spark, moss or tide. " + BUDGET)
    return {"action": "explore", **_screen(applicant_id, amount)}


def preview_budget(amount: int, tool_context: ToolContext) -> dict:
    """Re-screen the current applicant at a hypothetical amount without changing any state.

    Args:
        amount: Proposed whole dollars from 1 to 1000000.
    """
    if not _valid(amount):
        return problem("what_if", BUDGET)
    state = tool_context.state
    if not (key := state.get("applicant_id")):
        return problem("what_if", START, missing=True)
    old = [d.grant_id for d in rank(APPLICANTS[key], state["amount"]) if d.eligible]
    new = _screen(key, amount)
    return {
        "action": "what_if",
        **new,
        "baseline": state["amount"],
        "gained": [g for g in new["ranked"] if g not in old],
        "lost": [g for g in old if g not in new["ranked"]],
    }


def explain_grant(grant_id: str, tool_context: ToolContext) -> dict:
    """Explain eligibility and evidence using the committed budget, never a preview.

    Args:
        grant_id: Catalog identifier such as G02.
    """
    if grant_id not in GRANTS:
        return problem("why", "Unknown grant. Choose G01 through G08.")
    state = tool_context.state
    if not (key := state.get("applicant_id")):
        return problem("why", START, missing=True)
    decision = assess(APPLICANTS[key], GRANTS[grant_id], state["amount"])
    alternative = budget_alternative(APPLICANTS[key], state["amount"], [decision])
    return {
        "action": "why",
        "status": "ok",
        "applicant_id": key,
        "grant_id": grant_id,
        "amount": state["amount"],
        "eligible": decision.eligible,
        "reasons": list(decision.reasons),
        "overlap": list(decision.overlap),
        "score": decision.score,
        "alternative": alternative,
    }


def save_grant(grant_id: str, tool_context: ToolContext) -> dict:
    """Save one eligible grant once, without submitting an application.

    Args:
        grant_id: Grant to shortlist under the current committed budget.
    """
    check = explain_grant(grant_id, tool_context)
    if check["status"] != "ok":
        return {**check, "action": "save"}
    if not check["eligible"]:
        return problem(
            "save", f"Not saved: {grant_id} is ineligible. " + " ".join(check["reasons"])
        )
    saved = tool_context.state.get("saved", [])
    if grant_id not in saved:
        tool_context.state["saved"] = [*saved, grant_id]
    return {**show_shortlist(tool_context), "action": "save"}


def show_shortlist(tool_context: ToolContext) -> dict:
    """Read the current session's shortlist without modifying it."""
    return {"action": "saved", "status": "ok", "saved": list(tool_context.state.get("saved", []))}


async def recall_decisions(query: str, tool_context: ToolContext) -> dict:
    """Search decisions remembered from this and earlier sessions, without changing anything.

    Args:
        query: Words naming an applicant, grant or theme, such as robotics shortlist.
    """
    text = " ".join(query.split())[:120] if isinstance(query, str) else ""
    if not text:
        return problem("recall", "Say what to look for. Try: recall robotics", missing=True)
    try:
        found = await tool_context.search_memory(text)
    except ValueError:
        return problem("recall", "Decision memory is not available in this runtime.")
    notes = [
        {
            "text": memory.content.parts[0].text,
            "session": memory.custom_metadata.get("session"),
            "score": memory.custom_metadata.get("score"),
        }
        for memory in found.memories[:3]
        if memory.content and memory.content.parts and memory.content.parts[0].text
    ]
    return {
        "action": "recall",
        "status": "ok" if notes else "no_match",
        "query": text,
        "notes": notes,
        "current_session": tool_context.session.id,
    }


def reset_session(tool_context: ToolContext) -> dict:
    """Clear the active applicant, amount, pending question and shortlist for this session."""
    for key in ("applicant_id", "amount", "pending"):
        tool_context.state[key] = None
    tool_context.state["saved"] = []
    return {
        "action": "reset",
        "status": "ok",
        "message": "Cleared your working selection. " + START,
    }


def guide(invalid: bool = False) -> dict:
    """List the supported commands; use invalid for unrecognized or malformed input."""
    if invalid:
        return problem(
            "invalid", "I could not match that request. Type “help” for the supported commands."
        )
    return {
        "action": "help",
        "status": "ok",
        "message": "Choose a fictional applicant:\n"
        + "\n".join(f"  {a.id}: {a.name} — {', '.join(a.tags)}" for a in APPLICANTS.values())
        + "\nCommands: match spark 12000 · why G02 · what if 8000 · save G01 · saved · "
        + "recall robotics · reset"
        + "\nAmounts are whole dollars from $1 through $1,000,000. "
        + "A command ending in “?” only reads; it never changes your selection.",
    }


TOOLS = (
    find_grants,
    explore_grants,
    preview_budget,
    explain_grant,
    save_grant,
    show_shortlist,
    recall_decisions,
    reset_session,
    guide,
)
