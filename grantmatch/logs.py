"""Structured turn logs: Python logging with Cloud Logging's JSON handler.

Each record is one JSON line with a severity and, when a span is active, the
OpenTelemetry trace and span IDs, so logs and traces can be joined.
"""

import logging
import sys
from typing import IO

from google.cloud.logging_v2.handlers import StructuredLogHandler

LOGGER = logging.getLogger("grantmatch.turns")


class _RelativeSource(logging.Filter):
    """Report where a record came from without an installation or home path."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.source_location = {
            "file": f"grantmatch/{record.filename}",
            "line": record.lineno,
            "function": record.funcName,
        }
        return True


class _Handler(StructuredLogHandler):
    def emit_instrumentation_info(self) -> None:
        """Skip the library's one-off banner record, which embeds installation paths."""


def configure(stream: IO | None = None) -> logging.Handler:
    """Send turn records to ``stream`` (standard error by default) as JSON lines."""
    handler = _Handler(stream=stream or sys.stderr, labels={"app": "grantmatch"})
    handler.filters.insert(0, _RelativeSource())
    LOGGER.handlers[:] = [handler]
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    return handler


def turn_event(event: dict) -> None:
    """Log one trace event. Events hold identifiers, enums and timings, never input text."""
    level = logging.ERROR if event.get("stage") == "error" else logging.INFO
    LOGGER.log(level, "turn.%s", event.get("stage", "event"), extra={"json_fields": event})
