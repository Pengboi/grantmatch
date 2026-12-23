"""Personal details are removed before a turn is stored, searched, logged or sent to a model."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from google.adk.models.base_llm import BaseLlm

from grantmatch.planner import call
from grantmatch.privacy import INFO_TYPES, DlpRedactor, RedactionError, scrub
from grantmatch.runtime import APP, USER, Conversation

ROOT = Path(__file__).resolve().parents[1]


class Recorder(BaseLlm):
    model: str = "recorder"
    seen: list[str] = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.extend(part.text for turn in llm_request.contents for part in turn.parts)
        yield call("show_shortlist")


@pytest.mark.parametrize(
    ("text", "expected", "counts"),
    [
        (
            "Write to jo.smith+grants@example.org today",
            "Write to [EMAIL_ADDRESS] today",
            {"EMAIL_ADDRESS": 1},
        ),
        (
            "Call 555-010-0199 or +1 (555) 010-0142.",
            "Call [PHONE_NUMBER] or [PHONE_NUMBER].",
            {"PHONE_NUMBER": 2},
        ),
        (
            "SSN 078-05-1120 on file",
            "SSN [US_SOCIAL_SECURITY_NUMBER] on file",
            {"US_SOCIAL_SECURITY_NUMBER": 1},
        ),
        (
            "Card 4111 1111 1111 1111 expires soon",
            "Card [CREDIT_CARD_NUMBER] expires soon",
            {"CREDIT_CARD_NUMBER": 1},
        ),
        ("Server at 192.168.10.25 is down", "Server at [IP_ADDRESS] is down", {"IP_ADDRESS": 1}),
        (
            "jo@example.org, 555-010-0199 and jo@example.org again",
            "[EMAIL_ADDRESS], [PHONE_NUMBER] and [EMAIL_ADDRESS] again",
            {"EMAIL_ADDRESS": 2, "PHONE_NUMBER": 1},
        ),
    ],
)
def test_scrub_replaces_each_detail_with_its_type(text, expected, counts):
    assert scrub(text) == (expected, counts)


@pytest.mark.parametrize(
    "text",
    [
        "match spark 1000000",
        "match spark 1,000,000",
        "what if we request $12,000",
        "why G02",
        "Which grants close before 2030-06-15 or 2030-07-01?",
        "A card-like number that fails its checksum: 4111 1111 1111 1112",
        "Version 999.1.2.3 is not an address",
        "Budget lines of 12000 8000 5000 and 19000 dollars",
    ],
)
def test_scrub_leaves_amounts_dates_and_commands_alone(text):
    assert scrub(text) == (text, {})


def test_details_never_reach_the_model_transcript_trace_or_store(tmp_path):
    store = tmp_path / "sessions.db"
    private = "jo.private@example.org"

    async def run():
        model, trace = Recorder(), []
        async with Conversation(model=model, trace=trace.append, store=store) as chat:
            plain = await chat.send("match spark 12000")
            assert "redacted" not in plain
            trace.clear()
            reply = await chat.send(f"What is saved? Reply to {private} or 555-010-0199")
            assert reply["redacted"] == {"EMAIL_ADDRESS": 1, "PHONE_NUMBER": 1}
            assert model.seen[-1] == "What is saved? Reply to [EMAIL_ADDRESS] or [PHONE_NUMBER]"
            assert trace[-1]["stage"] == "brief" and trace[-1]["redactions"] == 2
            session = await chat.runner.session_service.get_session(
                app_name=APP, user_id=USER, session_id=chat.session_id
            )
            transcript = json.dumps([event.model_dump(mode="json") for event in session.events])
            assert "[EMAIL_ADDRESS]" in transcript
            for leaked in (private, "555-010-0199"):
                assert leaked not in transcript and leaked not in json.dumps(trace)
                assert leaked not in json.dumps(reply)
            # A recall query is cleaned too, before it is embedded and searched.
            recalled = await chat.send(f"recall {private}")
            assert recalled["query"] == "[email_address]" and recalled["redacted"] == {
                "EMAIL_ADDRESS": 1
            }

    asyncio.run(run())
    assert private.encode() not in store.read_bytes()
    assert b"555-010-0199" not in store.read_bytes()


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("secret parse detail")
        return self._payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.calls, self._response, self._error = [], response, error

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        if self._error:
            raise self._error
        return self._response


def test_cloud_dlp_runs_after_local_detectors_with_the_documented_request():
    async def run():
        cleaned = "Reach [EMAIL_ADDRESS] at [STREET] or [PHONE_NUMBER]"
        session = FakeSession(
            FakeResponse(
                payload={
                    "item": {"value": cleaned},
                    "overview": {
                        "transformationSummaries": [
                            {"infoType": {"name": "PHONE_NUMBER"}, "results": [{"count": "1"}]},
                            {"infoType": {"name": "UNREQUESTED_TYPE"}, "results": [{"count": "9"}]},
                        ]
                    },
                }
            )
        )
        redactor = DlpRedactor("demo-project-123", session, location="europe-west1")
        text, found = await redactor("Reach jo@example.org at [STREET] or 0044 20 7946 0958")
        assert text == cleaned and found == {"EMAIL_ADDRESS": 1, "PHONE_NUMBER": 1}
        ((url, body, timeout),) = session.calls
        assert url == (
            "https://dlp.googleapis.com/v2/projects/demo-project-123"
            "/locations/europe-west1/content:deidentify"
        )
        assert timeout == 10
        # The address found locally never leaves the machine, even for the second pass.
        assert body["item"] == {"value": "Reach [EMAIL_ADDRESS] at [STREET] or 0044 20 7946 0958"}
        assert [t["name"] for t in body["inspectConfig"]["infoTypes"]] == list(INFO_TYPES)
        assert body["deidentifyConfig"]["infoTypeTransformations"]["transformations"] == [
            {"primitiveTransformation": {"replaceWithInfoTypeConfig": {}}}
        ]
        blank = FakeSession()
        assert await DlpRedactor("demo-project-123", blank)("   ") == ("   ", {})
        assert blank.calls == []

    asyncio.run(run())


@pytest.mark.parametrize(
    ("session", "message"),
    [
        (FakeSession(FakeResponse(status_code=403, payload={})), "Cloud DLP HTTP 403"),
        (FakeSession(FakeResponse(payload=None)), "Cloud DLP ValueError"),
        (FakeSession(FakeResponse(payload={"item": {}})), "Cloud DLP KeyError"),
        (FakeSession(FakeResponse(payload={"item": {"value": 7}})), "Cloud DLP returned no text"),
        (FakeSession(error=TimeoutError("secret endpoint detail")), "Cloud DLP TimeoutError"),
    ],
)
def test_cloud_dlp_failure_stops_the_turn_before_anything_is_processed(session, message):
    async def run():
        model, trace = Recorder(), []
        redactor = DlpRedactor("demo-project-123", session)
        async with Conversation(model=model, trace=trace.append, redactor=redactor) as chat:
            seen = len(model.seen)
            with pytest.raises(RedactionError) as caught:
                await chat.send("What is on my shortlist right now?")
            assert str(caught.value) == message and "secret" not in str(caught.value)
            assert caught.value.__cause__ is None
            assert len(model.seen) == seen and chat.last_calls == []
            assert trace == [
                {
                    "trace_id": None,
                    "stage": "error",
                    "error_type": "RedactionError",
                    "elapsed_ms": trace[0]["elapsed_ms"],
                }
            ]
            session_ = await chat.runner.session_service.get_session(
                app_name=APP, user_id=USER, session_id=chat.session_id
            )
            assert session_.events == []

    asyncio.run(run())


@pytest.mark.parametrize(
    ("project", "location"), [("Display Name", "global"), ("demo-project-123", "../other")]
)
def test_cloud_dlp_needs_an_explicit_project_and_a_plain_location(project, location):
    with pytest.raises(ValueError):
        DlpRedactor(project, FakeSession(), location=location)


def test_cli_reports_what_was_removed_without_repeating_it():
    env = {key: value for key, value in os.environ.items() if not key.startswith("OTEL_")}
    env["PYTHONPATH"] = str(ROOT)
    done = subprocess.run(
        [sys.executable, "-m", "grantmatch", "--json", "Email jo.private@example.org about G02"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert done.returncode == 0, done.stderr
    assert "Removed before processing: EMAIL_ADDRESS ×1." in done.stderr
    assert json.loads(done.stdout)["redacted"] == {"EMAIL_ADDRESS": 1}
    assert "jo.private" not in done.stdout + done.stderr
