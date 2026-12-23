"""One ADK session per conversation: in memory by default, or in a local SQLite file."""

import asyncio
import re
import sqlite3
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from google.adk.agents.run_config import RunConfig
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import InMemoryRunner, Runner
from google.genai import types
from opentelemetry.trace import StatusCode, get_tracer

from .agent import build_agent
from .vertex import ConfigurationError, provider_error

APP = "grantmatch"
USER = "demo"
SCOPE = "grantmatch"  # This application's own spans; ADK's use another scope.
DEFAULT_SESSION = "default"
_SESSION_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
# A no-op until grantmatch.telemetry.configure installs an exporter.
_tracer = get_tracer(SCOPE)
_UNREADABLE = "Cannot open the session store. Check the path or choose a new file."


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
    file, and a later conversation with the same ``session`` name resumes them.
    """

    def __init__(
        self,
        *,
        model: BaseLlm | None = None,
        team: Mapping[str, BaseLlm] | None = None,
        trace: Callable[[dict], None] | None = None,
        store: Path | None = None,
        session: str | None = None,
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
            self.runner = InMemoryRunner(agent=agent, app_name=APP)
            self.session_id = uuid4().hex
        else:
            self.session_id = DEFAULT_SESSION if session is None else session
            if not isinstance(self.session_id, str) or not _SESSION_NAME.fullmatch(self.session_id):
                raise ConfigurationError(
                    "Name a session with 1 to 32 lowercase letters, digits or hyphens."
                )
            self.runner = Runner(agent=agent, app_name=APP, session_service=_open(Path(store)))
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
        await self.runner.close()

    async def send(self, message: str) -> dict:
        async with self._lock:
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
                        reply = await self._run(message, record, started)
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
                return reply

    async def _run(self, message: str, record: dict, started: float) -> dict:
        content = types.Content(role="user", parts=[types.Part(text=message)])
        stream = self.runner.run_async(
            user_id=USER,
            session_id=self.session_id,
            new_message=content,
            run_config=RunConfig(max_llm_calls=len(self._targets) or 1),
        )
        async with aclosing(stream):
            return await self._collect(stream, record, started)

    async def _collect(self, stream: AsyncIterator[Event], record: dict, started: float) -> dict:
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
