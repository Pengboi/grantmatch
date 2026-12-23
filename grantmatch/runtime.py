"""One ADK session per conversation: in memory by default, or in a local SQLite file.

Each turn is cleaned of personal details first. After a turn that changes the committed
selection, long-term memory is consolidated in the background, off the reply path.
"""

import asyncio
import re
import sqlite3
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.agents.run_config import RunConfig
from google.adk.apps.app import App
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from opentelemetry.trace import StatusCode, get_tracer

from .agent import build_agent
from .memory import DecisionMemory
from .privacy import LocalRedactor
from .vertex import ConfigurationError, provider_error

APP = "grantmatch"
USER = "demo"
SCOPE = "grantmatch"  # This application's own spans; ADK's use another scope.
DEFAULT_SESSION = "default"
# Turns that can change the committed selection, and so what memory should say.
COMMITS = ("match", "save", "reset")
RedactorFn = Callable[[str], Awaitable[tuple[str, dict[str, int]]]]
_SESSION_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
# A no-op until grantmatch.telemetry.configure installs an exporter.
_tracer = get_tracer(SCOPE)
_UNREADABLE = "Cannot open the session store. Check the path or choose a new file."


def _context_cache() -> ContextCacheConfig:
    """Let ADK cache the static instruction and tool declarations of a hosted Gemini model.

    ADK creates a cache only once a request reaches Gemini's 4,096-token minimum, and a
    cache pays off only for a prefix that many requests share. Here the shared prefix is
    the instruction and tool declarations, roughly 700 tokens at four characters each, and
    the project fetches no documents: the catalog is eight fictional grants held in code.
    So no cache is created today. A catalog of hundreds of grants, or long funder
    guidelines kept in the instruction, would cross the minimum, and caching would then
    engage by itself.

    ADK marks the feature experimental and warns once per process when it is configured
    and again when it is first used; neither notice is actionable for someone running
    the CLI, so both are silenced here, narrowly.
    """
    warnings.filterwarnings(
        "ignore", message=r"\[EXPERIMENTAL\] GeminiContextCacheManager", category=UserWarning
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ContextCacheConfig(min_tokens=4096, ttl_seconds=900, cache_intervals=10)


def _open(path: Path):
    """Create ADK's SQLite session service. Setup hints never echo a local path."""
    from google.adk.sessions.sqlite_session_service import SqliteSessionService

    if path.is_dir() or not path.parent.is_dir():
        raise ConfigurationError("Point the store at a file in an existing folder.")
    try:
        return SqliteSessionService(db_path=str(path))
    except RuntimeError as error:
        raise ConfigurationError(_UNREADABLE) from error


class Conversation:
    """Serialize turns to prevent overlapping edits to the same session.

    With ``store``, the session's working state and transcript live in that SQLite
    file, and a later conversation with the same ``session`` name resumes them. The
    same file holds the decision memory that every session of the user can search.
    """

    def __init__(
        self,
        *,
        model: BaseLlm | None = None,
        team: Mapping[str, BaseLlm] | None = None,
        trace: Callable[[dict], None] | None = None,
        store: Path | None = None,
        session: str | None = None,
        redactor: RedactorFn | None = None,
    ):
        if team is not None:
            from .team import build_team

            if model is not None:
                raise ValueError("Choose a single navigator or a team, not both.")
            agent = build_team(team)
        else:
            agent = build_agent(model)
        self._targets = {role: llm.model for role, llm in (team or {}).items()}
        self._mode = "team" if team is not None else "navigator" if model is not None else "command"
        if store is None:
            if session is not None:
                raise ConfigurationError("A named session needs a store.")
            sessions = InMemorySessionService()
            self.session_id = uuid4().hex
        else:
            self.session_id = DEFAULT_SESSION if session is None else session
            if not isinstance(self.session_id, str) or not _SESSION_NAME.fullmatch(self.session_id):
                raise ConfigurationError(
                    "Name a session with 1 to 32 lowercase letters, digits or hyphens."
                )
            sessions = _open(Path(store))
        try:
            self.memory = DecisionMemory(None if store is None else Path(store))
        except sqlite3.Error as error:
            raise ConfigurationError(_UNREADABLE) from error
        app = App(
            name=APP,
            root_agent=agent,
            context_cache_config=None if self._mode == "command" else _context_cache(),
        )
        self.runner = Runner(app=app, session_service=sessions, memory_service=self.memory)
        self._redact = redactor or LocalRedactor()
        self._pending: set[asyncio.Task] = set()
        self.resumed = False
        self._trace = trace
        self._lock = asyncio.Lock()
        # Only for in-process evaluation. Never emit raw arguments to trace logs.
        self.last_calls: list[dict] = []

    async def __aenter__(self):
        sessions = self.runner.session_service
        key = {"app_name": APP, "user_id": USER, "session_id": self.session_id}
        try:
            self.resumed = await sessions.get_session(**key) is not None
            if not self.resumed:
                await sessions.create_session(**key)
        except sqlite3.Error as error:
            raise ConfigurationError(_UNREADABLE) from error
        return self

    async def __aexit__(self, *exc):
        try:
            await self._settle()
        finally:
            self.memory.close()
            await self.runner.close()

    async def _consolidate(self) -> None:
        """Bring long-term memory in line with the session. Runs after the reply is returned."""
        with _tracer.start_as_current_span(
            "grantmatch.memory.consolidate", record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                session = await self.runner.session_service.get_session(
                    app_name=APP, user_id=USER, session_id=self.session_id
                )
                await self.runner.memory_service.add_session_to_memory(session)
            except Exception as error:
                span.set_attribute("error.type", type(error).__name__)
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise

    async def _settle(self) -> None:
        """Wait for background consolidation. A failure is reported, never fatal to a turn."""
        pending, self._pending = self._pending, set()
        for outcome in await asyncio.gather(*pending, return_exceptions=True):
            if isinstance(outcome, Exception) and self._trace:
                self._trace(
                    {"trace_id": None, "stage": "memory", "error_type": type(outcome).__name__}
                )

    async def send(self, message: str) -> dict:
        async with self._lock:
            await self._settle()
            started = perf_counter()
            self.last_calls = []
            record = {}
            # The span carries outcomes only. Exception text can hold provider details.
            with _tracer.start_as_current_span(
                "grantmatch.turn", record_exception=False, set_status_on_exception=False
            ) as span:
                span.set_attribute("grantmatch.mode", self._mode)
                try:
                    async with asyncio.timeout(125 if self._targets else 30):
                        # Nothing downstream sees the original: not the transcript, the
                        # memory search, a log line or a hosted model.
                        message, found = await self._redact(message)
                        reply = await self._run(message, record, started, sum(found.values()))
                except Exception as error:
                    kind = provider_error(error)
                    span.set_attribute("error.type", kind)
                    span.set_status(StatusCode.ERROR, kind)
                    if record.get("trace_id"):
                        span.set_attribute("grantmatch.invocation_id", record["trace_id"])
                    if self._trace:
                        self._trace(
                            {
                                "trace_id": record.get("trace_id"),
                                "stage": "error",
                                "error_type": kind,
                                "elapsed_ms": round((perf_counter() - started) * 1000, 2),
                            }
                        )
                    raise
                span.set_attribute("grantmatch.invocation_id", record["trace_id"])
                span.set_attribute("grantmatch.action", reply["action"])
                span.set_attribute("grantmatch.status", reply["status"])
                if "review" in reply:
                    span.set_attribute("grantmatch.review", reply["review"])
                if found:
                    reply["redacted"] = found
                    span.set_attribute("grantmatch.redactions", sum(found.values()))
                if reply["action"] in COMMITS and reply["status"] in ("ok", "no_match"):
                    # Created inside the span, so the consolidation span joins this trace.
                    self._pending.add(asyncio.create_task(self._consolidate()))
                return reply

    async def _run(self, message: str, record: dict, started: float, redactions: int) -> dict:
        content = types.Content(role="user", parts=[types.Part(text=message)])
        stream = self.runner.run_async(
            user_id=USER,
            session_id=self.session_id,
            new_message=content,
            run_config=RunConfig(max_llm_calls=len(self._targets) or 1),
        )
        async with aclosing(stream):
            return await self._collect(stream, record, started, redactions)

    async def _collect(
        self, stream: AsyncIterator[Event], record: dict, started: float, redactions: int
    ) -> dict:
        data = None
        answer = None
        async for event in stream:
            record.clear()
            record["trace_id"] = event.invocation_id
            meta = event.custom_metadata or {}
            stage = None
            if calls := event.get_function_calls():
                record.update(
                    tool=calls[0].name,
                    origin="model" if meta.get("interpreted") else "command",
                    accepted=meta.get("accepted", True),
                )
                self.last_calls.extend({"tool": fn.name, "args": fn.args or {}} for fn in calls)
                stage = "route"
            elif responses := event.get_function_responses():
                data = responses[0].response
                record.update(tool=responses[0].name, status=data["status"], action=data["action"])
                if "ranked" in data:
                    record.update(eligible=len(data["ranked"]), excluded=len(data["excluded"]))
                stage = "tool"
            elif meta.get("role") in self._targets:
                stage = "analysis"
                record.update(
                    origin="model", accepted=meta["accepted"], duration_ms=meta["duration_ms"]
                )
            elif event.author == "BriefWriter" and event.content:
                answer = event.content.parts[0].text
                if data is not None:
                    record.update(status=data["status"], action=data["action"])
                    if meta.get("review"):
                        record["review"] = meta["review"]
                        data = {**data, "review": meta["review"]}
                if redactions:
                    record["redactions"] = redactions
                stage = "brief"
            if record.get("origin") == "model":
                if event.author in self._targets:
                    record["requested_model"] = self._targets[event.author]
                if event.usage_metadata:
                    record["tokens"] = event.usage_metadata.total_token_count
                if event.model_version:
                    record["model_version"] = event.model_version
            if stage and self._trace:
                self._trace(
                    {
                        **record,
                        "stage": stage,
                        "agent": event.author,
                        "elapsed_ms": round((perf_counter() - started) * 1000, 2),
                    }
                )
        if data is None or not answer:
            raise RuntimeError("The workflow did not return both a tool result and a brief.")
        return {**data, "text": answer}
