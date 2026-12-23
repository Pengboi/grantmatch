"""Long-term decision memory: an ADK memory service over a small local vector store.

A note records a committed decision, written from catalog facts and session state,
never from what the user typed. Notes are embedded as vectors and searched by cosine
similarity, so a later session can ask what an earlier one decided.

Why the store is local rather than Vertex AI Search, the RAG Engine or Memory Bank:

* The project has to run, and be tested in CI, with no account, credentials or
  network. Each hosted option needs a provisioned resource (a search data store, a
  RAG corpus or an Agent Engine) and a paid call for every write and every search.
* The data is tiny. A few short notes per session fit in one SQLite table, and a
  linear scan over them is faster than a network round trip.
* A note must change when the decision changes. ADK's hosted memory services ingest
  a session's events (the RAG service uploads their text, Memory Bank generates
  memories from them) instead of a derived note, so the user's words would leave the
  machine, and the ADK memory interface has no call to retract a note that a later
  decision supersedes. Here, consolidation replaces a session's notes outright.

The price is search quality: matching is lexical, not semantic (see ``embed``). That
is acceptable for eight fictional grants and would not be for a real catalog. Nothing
else depends on this class: ``recall_decisions`` calls ADK's ``search_memory`` and the
runtime calls ``add_session_to_memory``, so another ``BaseMemoryService`` can take
its place.
"""

import asyncio
import hashlib
import math
import re
import sqlite3
import threading
from array import array
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions.session import Session
from google.genai import types

from .catalog import APPLICANTS, GRANTS
from .scoring import MAX_AMOUNT, MIN_AMOUNT, rank

DIMENSIONS = 2048
MIN_SIMILARITY = 0.1
MAX_RESULTS = 3
_STOPWORDS = frozenset(
    "a an and any about at did do for in is of on our that the to was we what which with".split()
)
_SCHEMA = """CREATE TABLE IF NOT EXISTS decision_memory (
    app TEXT NOT NULL, user TEXT NOT NULL, session TEXT NOT NULL, key TEXT NOT NULL,
    text TEXT NOT NULL, vector BLOB NOT NULL, updated TEXT NOT NULL,
    PRIMARY KEY (app, user, session, key))"""

Embedder = Callable[[str], list[float]]


def _terms(text: str):
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word not in _STOPWORDS:
            yield word[:-1] if len(word) > 3 and word.endswith("s") else word


def embed(text: str) -> list[float]:
    """Deterministic offline embedding: signed feature hashing of words, unit length.

    This is lexical, not neural: "robotics" matches "Robotics", not "machines". Pass
    another ``Embedder`` to ``DecisionMemory`` to use a learned model.
    """
    vector = [0.0] * DIMENSIONS
    for word, count in Counter(_terms(text)).items():
        digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[int.from_bytes(digest[:4], "big") % DIMENSIONS] += sign * count
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def notes_for(state: dict) -> dict[str, str]:
    """Derive the notes that describe a session's committed selection right now."""
    applicant = APPLICANTS.get(state.get("applicant_id"))
    amount = state.get("amount")
    if applicant is None or type(amount) is not int or not MIN_AMOUNT <= amount <= MAX_AMOUNT:
        return {}
    eligible = [d for d in rank(applicant, amount) if d.eligible]
    if eligible:
        best = GRANTS[eligible[0].grant_id]
        outlook = (
            f"Leading grant: {best.id} {best.title} (fit {eligible[0].score}/100); "
            f"{len(eligible)} eligible."
        )
    else:
        outlook = "No grant was eligible at that amount."
    notes = {"request": f"{applicant.name} requested ${amount:,}. {outlook}"}
    for grant_id in state.get("saved") or []:
        if grant := GRANTS.get(grant_id):
            notes[f"saved:{grant.id}"] = (
                f"{applicant.name} shortlisted {grant.id} {grant.title} at ${amount:,}. "
                f"Themes: {', '.join(grant.tags)}. Prepare: {grant.evidence}"
            )
    return notes


class DecisionMemory(BaseMemoryService):
    """One row per note, replaced as a session's selection changes and searched by vector."""

    def __init__(self, path: Path | None = None, embedder: Embedder = embed):
        self._embed = embedder
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _sync(self, app: str, user: str, session: str, notes: dict[str, str]) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        rows = [
            (app, user, session, key, text, array("f", self._embed(text)).tobytes(), now)
            for key, text in notes.items()
        ]
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM decision_memory WHERE app = ? AND user = ? AND session = ?",
                (app, user, session),
            )
            self._db.executemany("INSERT INTO decision_memory VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    def _search(self, app: str, user: str, query: str) -> list[tuple]:
        target = self._embed(query)
        with self._lock:
            rows = self._db.execute(
                "SELECT session, key, text, vector, updated FROM decision_memory "
                "WHERE app = ? AND user = ?",
                (app, user),
            ).fetchall()
        scored = []
        for session, key, text, blob, updated in rows:
            vector = array("f")
            vector.frombytes(blob)
            score = sum(a * b for a, b in zip(target, vector, strict=True))
            if score >= MIN_SIMILARITY:
                scored.append((-score, session, key, text, updated))
        return sorted(scored)[:MAX_RESULTS]

    async def add_session_to_memory(self, session: Session) -> None:
        """Consolidate: replace this session's notes with ones that match its state now."""
        notes = notes_for(dict(session.state))
        await asyncio.to_thread(self._sync, session.app_name, session.user_id, session.id, notes)

    async def search_memory(self, *, app_name: str, user_id: str, query: str):
        found = await asyncio.to_thread(self._search, app_name, user_id, query)
        return SearchMemoryResponse(
            memories=[
                MemoryEntry(
                    id=f"{session}:{key}",
                    author="grantmatch",
                    timestamp=updated,
                    content=types.Content(role="user", parts=[types.Part(text=text)]),
                    custom_metadata={"session": session, "score": round(-negative, 3)},
                )
                for negative, session, key, text, updated in found
            ]
        )
