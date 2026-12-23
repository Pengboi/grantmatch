"""Compact a session's history into a small, typed summary for the hosted interpreter.

The model never receives earlier prompts or replies. It receives the committed
selection, the outcome of the last few turns in full, and one folded summary of
everything older, so a request stays the same size however long a session runs.
"""

from collections import Counter
from collections.abc import Iterable, Mapping

from .catalog import APPLICANTS, GRANTS

RECENT_TURNS = 4
MAX_AMOUNTS = 6
_ACTIONS = (
    "match",
    "explore",
    "what_if",
    "why",
    "save",
    "saved",
    "recall",
    "reset",
    "help",
    "invalid",
)
_STATUSES = ("ok", "no_match", "needs_input", "invalid")


def _grants(value: object) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(i, str) and i in GRANTS for i in value):
        return list(value)
    return None


def outcome(result: Mapping) -> dict | None:
    """Project one tool result onto catalog identifiers and whole numbers, never free text."""
    action, status = result.get("action"), result.get("status")
    if action not in _ACTIONS or status not in _STATUSES:
        return None
    entry: dict = {"action": action, "status": status}
    if result.get("applicant_id") in APPLICANTS:
        entry["applicant_id"] = result["applicant_id"]
    if result.get("grant_id") in GRANTS:
        entry["grant_id"] = result["grant_id"]
    if type(result.get("amount")) is int:
        entry["amount"] = result["amount"]
    if type(result.get("eligible")) is bool:
        entry["eligible"] = result["eligible"]
    for key in ("ranked", "saved"):
        if (ids := _grants(result.get(key))) is not None:
            entry[key] = ids
    return entry


def _fold(older: list[dict]) -> dict:
    """Summarize turns that left the recent window: what happened, not each step."""
    amounts: list[int] = []
    for turn in reversed(older):
        if "amount" in turn and turn["amount"] not in amounts:
            amounts.append(turn["amount"])
    return {
        "turns": len(older),
        "actions": dict(sorted(Counter(turn["action"] for turn in older).items())),
        "grants": sorted({turn["grant_id"] for turn in older if "grant_id" in turn}),
        "amounts": sorted(amounts[:MAX_AMOUNTS]),
    }


def digest(state: Mapping, results: Iterable[Mapping]) -> dict:
    """Return the compacted context, or an empty dict when there is nothing to carry."""
    turns = [entry for result in results if (entry := outcome(result))]
    summary: dict = {}
    if state.get("applicant_id") in APPLICANTS and type(state.get("amount")) is int:
        summary["active"] = {
            "applicant_id": state["applicant_id"],
            "amount": state["amount"],
            "saved": _grants(state.get("saved")) or [],
        }
    if turns:
        summary["recent"] = turns[-RECENT_TURNS:]
    if older := turns[:-RECENT_TURNS]:
        summary["earlier"] = _fold(older)
    return summary
