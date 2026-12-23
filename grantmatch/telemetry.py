"""Opt-in OpenTelemetry export. Without it, ADK's built-in spans go nowhere."""

import os
import sys
from collections.abc import Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status

from .runtime import SCOPE
from .vertex import ConfigurationError

MODES = ("console", "otlp")
CAPTURE = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
ENDPOINTS = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")


def _line(span: ReadableSpan) -> str:
    return span.to_json(indent=None) + "\n"


def _redact(span: ReadableSpan) -> ReadableSpan:
    """Keep the shape and timing of a failure, never its message or stack trace."""
    scope = span.instrumentation_scope
    if (scope is not None and scope.name == SCOPE) or not (span.events or span.status.description):
        return span
    events = [
        Event(
            event.name,
            {k: v for k, v in (event.attributes or {}).items() if k == "exception.type"},
            event.timestamp,
        )
        for event in span.events
    ]
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=span.attributes,
        events=events,
        links=span.links,
        kind=span.kind,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=scope,
    )


class Redacted(SpanExporter):
    """Third-party spans record exception text, which can hold provider or path details."""

    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([_redact(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def configure(mode: str) -> TracerProvider:
    """Install the process-wide tracer provider. Call once, before the first turn.

    ``console`` writes one JSON span per line to standard error. ``otlp`` sends spans
    over OTLP/HTTP to the collector named by the standard endpoint variables; there
    is no implicit localhost default.
    """
    if mode not in MODES:
        raise ConfigurationError("Choose console or otlp.")
    if mode == "otlp" and not any(os.environ.get(name) for name in ENDPOINTS):
        raise ConfigurationError("Set OTEL_EXPORTER_OTLP_ENDPOINT to your collector first.")
    # ADK can attach prompts, tool arguments and tool results to its spans. Keep them
    # out unless the operator has asked for them explicitly.
    os.environ.setdefault(CAPTURE, "false")
    provider = TracerProvider(resource=Resource.create({"service.name": SCOPE}))
    if mode == "console":
        exporter = ConsoleSpanExporter(out=sys.stderr, formatter=_line)
        provider.add_span_processor(SimpleSpanProcessor(Redacted(exporter)))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(Redacted(OTLPSpanExporter())))
    trace.set_tracer_provider(provider)
    return provider
