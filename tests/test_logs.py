"""Turn logs are structured records from a logging library, joined to traces by ID."""

import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from grantmatch import logs

ROOT = Path(__file__).resolve().parents[1]
TRACE, SPAN = "logging.googleapis.com/trace", "logging.googleapis.com/spanId"


def _cli(*args: str) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith(("OTEL_", "ADK_"))}
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "grantmatch", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_records_carry_severity_fields_and_a_relative_source():
    stream = io.StringIO()
    handler = logs.configure(stream)
    try:
        logs.turn_event({"trace_id": "turn-1", "stage": "route", "tool": "find_grants"})
        logs.turn_event({"trace_id": "turn-1", "stage": "error", "error_type": "TimeoutError"})
    finally:
        logs.LOGGER.removeHandler(handler)
    route, error = (json.loads(line) for line in stream.getvalue().splitlines())
    assert route["message"] == "turn.route" and route["severity"] == "INFO"
    assert route["tool"] == "find_grants" and route["trace_id"] == "turn-1"
    assert route["logging.googleapis.com/labels"] == {
        "python_logger": "grantmatch.turns",
        "app": "grantmatch",
    }
    assert error["message"] == "turn.error" and error["severity"] == "ERROR"
    assert error["error_type"] == "TimeoutError"
    source = route["logging.googleapis.com/sourceLocation"]
    assert source["file"] == "grantmatch/logs.py" and source["function"] == "turn_event"
    assert isinstance(handler, logging.Handler) and not logs.LOGGER.propagate


def test_cli_trace_is_one_json_record_per_stage_without_local_paths():
    done = _cli("--trace", "--json", "match tide 8000", "why G02")
    assert done.returncode == 0, done.stderr
    records = [json.loads(line) for line in done.stderr.splitlines()]
    assert [record["message"] for record in records] == [
        "turn.route",
        "turn.tool",
        "turn.brief",
    ] * 2
    assert {record["severity"] for record in records} == {"INFO"}
    assert records[1]["eligible"] + records[1]["excluded"] == 8
    assert len({record["trace_id"] for record in records}) == 2
    # No exporter is active, so there is no span to point at.
    assert {record[TRACE] for record in records} == {""}
    for private in (str(ROOT), str(Path.home()), "tide", "Tide Harbor"):
        assert private not in done.stderr


def test_log_records_point_at_the_span_of_their_turn():
    done = _cli("--trace", "--otel", "console", "--json", "match tide 8000")
    assert done.returncode == 0, done.stderr
    lines = [json.loads(line) for line in done.stderr.splitlines() if line.startswith("{")]
    records = [line for line in lines if "severity" in line]
    spans = {line["context"]["span_id"]: line for line in lines if "context" in line}
    (turn,) = [span for span in spans.values() if span["name"] == "grantmatch.turn"]
    turn_trace = turn["context"]["trace_id"].removeprefix("0x")
    assert len(records) == 3
    for record in records:
        assert record[TRACE].endswith(turn_trace)
        assert f"0x{record[SPAN]}" in spans
