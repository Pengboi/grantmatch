"""Closed evidence handoffs: models select and prioritize, never write panel text."""

import json

from .catalog import APPLICANTS, AS_OF, GRANTS

Cards = dict[str, dict[str, str]]
Decisions = dict[str, dict]
_PANEL = ("discovery", "eligibility", "strategy", "critique")
_DIRECTIONS = {
    "discovery": "Select the card_id that best identifies the leading opportunity or lack of a match.",
    "eligibility": "Select the card_id that explains the decisive qualifying rule or exclusion.",
    "strategy": "Select the most useful feasible next step by card_id. Distinguish previews from commitments.",
    "critique": (
        "Check all three selections against the screen and each other. Choose the most relevant "
        "caution by card_id. Set approved to false for inconsistent recommendations, true otherwise."
    ),
    "report": "Return order with each of the four selected roles exactly once, most important first.",
}


def instruction(role: str) -> str:
    if role not in _DIRECTIONS:
        raise ValueError("Unknown panel role")
    return (
        f"{role.capitalize()}: {_DIRECTIONS[role]} Use only the supplied synthetic evidence. "
        "Prioritize the listed question topics. Return only the requested JSON object, without prose or markup."
    )


def _facts(screen: dict) -> dict:
    """Project tool output onto catalog identifiers and typed task facts, never free text."""
    facts = {}
    for key, choices in (
        ("action", ("match", "explore", "what_if", "why", "save", "saved", "reset", "help")),
        ("status", ("ok", "no_match", "needs_input", "invalid")),
        ("applicant_id", APPLICANTS),
        ("grant_id", GRANTS),
    ):
        value = screen.get(key)
        if isinstance(value, str) and value in choices:
            facts[key] = value
    for key in ("amount", "baseline", "score"):
        if type(screen.get(key)) is int:
            facts[key] = screen[key]
    if type(screen.get("eligible")) is bool:
        facts["eligible"] = screen["eligible"]
    if screen.get("as_of") == AS_OF.isoformat():
        facts["as_of"] = AS_OF.isoformat()
    scores = screen.get("scores")
    if isinstance(scores, dict) and all(
        k in GRANTS and type(v) is int and 0 < v <= 100 for k, v in scores.items()
    ):
        facts["scores"] = scores.copy()
    excluded = screen.get("excluded")
    if isinstance(excluded, dict) and all(key in GRANTS for key in excluded):
        facts["excluded"] = list(excluded)
    alt = screen.get("alternative")
    if (
        isinstance(alt, dict)
        and isinstance(alt.get("grant_id"), str)
        and alt["grant_id"] in GRANTS
        and all(type(alt.get(k)) is int for k in ("amount", "score", "delta"))
        and "amount" in facts
        and alt["amount"] == facts["amount"] + alt["delta"]
        and alt["amount"] > 0
        and 0 < alt["score"] <= 100
    ):
        facts["alternative"] = {key: alt[key] for key in ("grant_id", "amount", "score", "delta")}
    for key in ("ranked", "gained", "lost", "saved"):
        ids = screen.get(key)
        if isinstance(ids, list) and all(isinstance(i, str) and i in GRANTS for i in ids):
            facts[key] = ids.copy()
    return facts


def focus(question: str) -> list[str]:
    """Share a small topic vocabulary, not the raw prompt or previous turns."""
    hints = {
        "deadline": ("deadline", "closing", "expire", "late"),
        "evidence": ("evidence", "prepare", "document", "material"),
        "tradeoff": (
            "budget",
            "trade-off",
            "amount",
            "less",
            "higher",
            "change",
            "compare",
            "gain",
            "lose",
            "reduced",
        ),
        "eligibility": ("qualif", "eligible", "require", "reason", "restriction"),
    }
    text = question.casefold()
    return [topic for topic, words in hints.items() if any(word in text for word in words)]


def payload(role: str, cards: Cards, decisions: Decisions, screen: dict) -> dict:
    if role not in _DIRECTIONS:
        raise ValueError("Unknown panel role")
    data = {"screen": _facts(screen)}
    if role != "report":
        data["cards"] = cards[role].copy()
    selected = {}
    for prior in _PANEL:
        if prior == role:
            break
        if prior not in decisions and role not in ("critique", "report"):
            continue  # Specialists can also work independently.
        pick = _checked(prior, decisions.get(prior), cards)
        key = pick["card_id"]
        selected[prior] = {**pick, "statement": cards[prior][key]}
    if selected:
        data["selected"] = selected
    return data


def schema(role: str, cards: Cards, decisions: Decisions) -> dict:
    if role == "report":
        properties = {
            "order": {
                "type": "array",
                "items": {"type": "string", "enum": list(_PANEL)},
                "minItems": len(_PANEL),
                "maxItems": len(_PANEL),
            }
        }
    elif role in _PANEL:
        properties = {"card_id": {"type": "string", "enum": list(cards[role])}}
        if role == "critique":
            properties["approved"] = {"type": "boolean"}
    else:
        raise ValueError("Unknown panel role")
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _unique(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _checked(role: str, obj: object, cards: Cards) -> dict:
    if not isinstance(obj, dict) or role not in _DIRECTIONS:
        raise ValueError("Invalid role decision")
    if role == "report":
        order = obj.get("order")
        if (
            obj.keys() != {"order"}
            or not isinstance(order, list)
            or len(order) != len(_PANEL)
            or not all(name in order for name in _PANEL)
        ):
            raise ValueError("Expected each panel role exactly once")
    else:
        keys = {"card_id", "approved"} if role == "critique" else {"card_id"}
        key = obj.get("card_id")
        if obj.keys() != keys or not isinstance(key, str) or key not in cards[role]:
            raise ValueError("Invalid evidence selection")
        if role == "critique" and obj["approved"] is not True:
            raise ValueError("Critique did not approve the recommendations")
    return obj


def validate(role: str, raw: str, cards: Cards, decisions: Decisions) -> dict:
    if not isinstance(raw, str) or len(raw) > 4096:
        raise ValueError("Expected a short JSON response")
    try:
        obj = json.loads(raw, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Excessive JSON nesting") from exc
    return _checked(role, obj, cards)


def render_panel(cards: Cards, decisions: Decisions) -> str:
    order = _checked("report", decisions.get("report"), cards)["order"]
    lines = []
    for role in order:
        pick = _checked(role, decisions.get(role), cards)
        lines.append(f"{role.capitalize()}: {cards[role][pick['card_id']]}")
    return "\n".join(lines)
