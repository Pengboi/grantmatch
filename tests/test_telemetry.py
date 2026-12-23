"""Span export is opt-in, exercised through the real CLI, and never carries inputs."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from grantmatch import telemetry
from grantmatch.runtime import SCOPE
from grantmatch.vertex import ConfigurationError

ROOT = Path(__file__).resolve().parents[1]
# Markers contain letters outside the hexadecimal alphabet, so a random ID cannot match.
FAILING_MODEL = """
import asyncio
from google.adk.models.base_llm import BaseLlm
from grantmatch import telemetry
from grantmatch.runtime import Conversation


class Failing(BaseLlm):
    model: str = "failing"

    async def generate_content_async(self, llm_request, stream=False):
        raise RuntimeError("zq-provider-detail")
        yield


async def main():
    async with Conversation(model=Failing()) as chat:
        try:
            await chat.send("a free-form zebra question")
        except RuntimeError:
            pass


provider = telemetry.configure("console")
asyncio.run(main())
provider.shutdown()
"""


def _python(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    inherited = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("OTEL_", "ADK_")) and not key.lower().endswith("_proxy")
    }
    inherited.update(PYTHONPATH=str(ROOT), **(env or {}))
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, env=inherited, capture_output=True, text=True, timeout=90
    )


def _spans(stderr: str) -> list[dict]:
    return [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]


def test_no_exporter_means_no_spans():
    done = _python("-m", "grantmatch", "--json", "match tide 8000")
    assert done.returncode == 0 and _spans(done.stderr) == []


def test_console_export_links_each_turn_and_omits_inputs():
    done = _python(
        "-m", "grantmatch", "--otel", "console", "--json", "match tide 8000", "a zebra request"
    )
    assert done.returncode == 0, done.stderr
    assert [json.loads(line)["action"] for line in done.stdout.splitlines()] == ["match", "invalid"]
    spans = _spans(done.stderr)
    turns = [span for span in spans if span["name"] == "grantmatch.turn"]
    assert [turn["attributes"]["grantmatch.action"] for turn in turns] == ["match", "invalid"]
    assert [turn["attributes"]["grantmatch.status"] for turn in turns] == ["ok", "invalid"]
    assert all(turn["parent_id"] is None for turn in turns)
    assert all(turn["attributes"]["grantmatch.mode"] == "command" for turn in turns)
    assert all(span["resource"]["attributes"]["service.name"] == "grantmatch" for span in spans)
    first, second = (turn["context"]["trace_id"] for turn in turns)
    assert first != second
    # ADK's own spans nest under the turn and share its trace.
    tool = next(span for span in spans if span["name"] == "execute_tool find_grants")
    assert tool["context"]["trace_id"] == first and tool["parent_id"] is not None
    assert tool["attributes"]["gcp.vertex.agent.tool_call_args"] == "{}"
    assert tool["attributes"]["gcp.vertex.agent.tool_response"] == "{}"
    invocation = next(
        span["attributes"]["gcp.vertex.agent.invocation_id"]
        for span in spans
        if span["name"] == "call_llm" and span["context"]["trace_id"] == first
    )
    assert turns[0]["attributes"]["grantmatch.invocation_id"] == invocation
    assert "zebra" not in done.stderr


def test_failed_turn_exports_the_error_type_but_not_its_text():
    done = _python("-c", FAILING_MODEL)
    assert done.returncode == 0, done.stderr
    spans = _spans(done.stderr)
    (turn,) = [span for span in spans if span["name"] == "grantmatch.turn"]
    assert turn["status"]["status_code"] == "ERROR"
    assert turn["attributes"]["error.type"] == "RuntimeError"
    assert turn["attributes"]["grantmatch.mode"] == "navigator"
    failed = [span for span in spans if span["name"] != "grantmatch.turn" and span["events"]]
    assert failed
    for span in failed:
        assert span["status"] == {"status_code": "ERROR"}
        assert [(e["name"], e["attributes"]) for e in span["events"]] == [
            ("exception", {"exception.type": "RuntimeError"})
        ]
    for private in ("zq-provider-detail", "zebra", "Traceback"):
        assert private not in done.stderr


def test_otlp_export_posts_spans_to_the_configured_collector():
    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers.get("Content-Type"), body))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        done = _python(
            "-m",
            "grantmatch",
            "--otel",
            "otlp",
            "match tide 8000",
            env={"OTEL_EXPORTER_OTLP_ENDPOINT": endpoint},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert done.returncode == 0, done.stderr
    assert received and {path for path, _, _ in received} == {"/v1/traces"}
    assert {kind for _, kind, _ in received} == {"application/x-protobuf"}
    payload = b"".join(body for _, _, body in received)
    assert b"grantmatch.turn" in payload and b"execute_tool find_grants" in payload


def test_exporter_strips_exception_text_from_third_party_spans_only():
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(telemetry.Redacted(memory)))
    for scope in ("third.party", SCOPE):
        with pytest.raises(ValueError):
            with provider.get_tracer(scope).start_as_current_span("work") as span:
                span.set_attribute("kept", "yes")
                raise ValueError("zq-private-detail")
    with provider.get_tracer("third.party").start_as_current_span("quiet"):
        pass
    foreign, own, quiet = memory.get_finished_spans()
    provider.shutdown()
    assert foreign.name == "work" and foreign.attributes["kept"] == "yes"
    assert foreign.status.status_code is StatusCode.ERROR and foreign.status.description is None
    assert [(event.name, dict(event.attributes)) for event in foreign.events] == [
        ("exception", {"exception.type": "ValueError"})
    ]
    assert foreign.end_time >= foreign.start_time and foreign.context.trace_id
    # The application's own scope never records exception text, so it passes through.
    assert "zq-private-detail" in own.status.description
    assert quiet.status.status_code is StatusCode.UNSET and not quiet.events


def test_configure_rejects_unknown_modes_and_a_missing_collector(monkeypatch):
    for name in telemetry.ENDPOINTS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigurationError, match="console or otlp"):
        telemetry.configure("zipkin")
    with pytest.raises(ConfigurationError, match="OTEL_EXPORTER_OTLP_ENDPOINT"):
        telemetry.configure("otlp")
    assert telemetry.CAPTURE not in os.environ
