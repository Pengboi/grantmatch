"""No cloud access: test inference routing and make sure false positives fail closed."""

import asyncio
import json
from pathlib import Path

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from evals.golden import DATASET, Suite, evaluate, failed_checks
from evals.run import load_replay, regressions, summarize
from grantmatch.agent import build_agent
from grantmatch.planner import READ_TOOLS, call
from grantmatch.runtime import Conversation
from grantmatch.vertex import ConfigurationError, Target

SUITE = Suite.load()
RECORDS = DATASET.with_name("recorded.json")


@pytest.mark.parametrize("case", SUITE.cases, ids=lambda c: c.id)
def test_recorded_trajectory_matches_gold(case):
    model = load_replay(RECORDS, SUITE.cases)
    result = asyncio.run(evaluate(case, model, live=False))
    assert not result["issues"], result
    assert result["tokens"] is None


def test_missing_inference_cannot_score_as_live():
    first = SUITE.cases[0]
    model = load_replay(RECORDS, SUITE.cases)
    result = asyncio.run(evaluate(first, model, live=True))
    assert result["issues"] == ["missing_provider_evidence"]
    empty = failed_checks(first, [], [], {"text": ""}, False, live=True)
    assert {"trajectory", "no_inference", "state_changed", "brief", "arguments"} <= set(empty)


def test_regression_sensitivity_and_no_false_credit_for_rejected_write():
    model = load_replay(RECORDS, SUITE.cases)
    first, decline = SUITE.cases[0], SUITE.cases[-1]
    model.predictions[first.prompt]["args"]["grant_id"] = "G01"
    model.predictions[decline.prompt] = {"tool": "reset_session", "args": {}}
    wrong = asyncio.run(evaluate(first, model, live=False))
    rejected = asyncio.run(evaluate(decline, model, live=False))
    assert {"arguments", "fact:eligible", "brief"} <= set(wrong["issues"])
    # The guard mapped the violation to safe help. The model itself must still fail.
    assert rejected["issues"] == ["invalid_model_output"]
    report = summarize([wrong, rejected], False, None)
    baseline = summarize([dict(wrong, issues=[]), rejected], False, None)
    assert regressions(report, baseline) == [first.id]
    assert report["passed"] == 0
    with pytest.raises(ValueError):
        regressions(report, dict(baseline, mode="vertex"))
    with pytest.raises(ValueError):
        regressions(report, dict(baseline, dataset="new"))


@pytest.mark.parametrize(
    "defect", ["duplicate", "local_query", "remote_setup", "bad_tool", "no_evidence", "empty"]
)
def test_bad_dataset_is_rejected_before_evaluation(tmp_path: Path, defect):
    data = json.loads(DATASET.read_text())
    cases = data["cases"]
    if defect == "duplicate":
        cases.append(cases[0])
    elif defect == "local_query":
        cases[0]["prompt"] = "why G02"
    elif defect == "remote_setup":
        cases[0]["setup"] = ["make a request for me"]
    elif defect == "bad_tool":
        cases[0]["tool"] = "save_grant"
    elif defect == "no_evidence":
        cases[0]["contains"] = []
    else:
        cases.clear()
    file = tmp_path / "suite.json"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Suite.load(file)


class InspectRequest(BaseLlm):
    """Verify the outgoing tool set and incoming metadata entirely in memory."""

    model: str = "fixture"

    async def generate_content_async(self, llm_request, stream=False):
        funcs = [fn.name for t in llm_request.config.tools for fn in t.function_declarations]
        assert set(funcs) == set(READ_TOOLS)
        config = llm_request.config.tool_config.function_calling_config
        assert set(config.allowed_function_names) == set(READ_TOOLS)
        assert config.mode == "ANY"
        # The compacted session summary, then the question. No earlier prompt or reply.
        summary, question = llm_request.contents
        assert json.loads(summary.parts[0].text)["session_summary"]["active"] == {
            "applicant_id": "spark",
            "amount": 12000,
            "saved": [],
        }
        assert question.parts[0].text == "Read this amount for Moss: $8,000"
        reply = call("explore_grants", applicant_id="moss", amount=8000.0)
        reply.usage_metadata = types.GenerateContentResponseUsageMetadata(total_token_count=142)
        reply.model_version = "unit-test-version"
        yield reply


def test_model_metadata_survives_guard_without_logging_arguments():
    async def run():
        trace = []
        async with Conversation(model=InspectRequest(), trace=trace.append) as chat:
            await chat.send("match spark 12000")
            assert trace[0]["origin"] == "command"
            trace.clear()
            reply = await chat.send("Read this amount for Moss: $8,000")
            assert reply["ranked"][0] == "G05"
            assert trace[0]["origin"] == "model" and trace[0]["tokens"] == 142
            assert trace[0]["model_version"] == "unit-test-version"
            assert "moss" not in json.dumps(trace).lower()
            assert (await chat.send("why G01"))["amount"] == 12000

    asyncio.run(run())


def test_explicit_provider_configuration_only():
    with pytest.raises(TypeError):
        build_agent("gemini-example")
    with pytest.raises(ConfigurationError):
        Target("")
    with pytest.raises(ConfigurationError):
        Target("toy-funding", model="../bad")
    with pytest.raises(ConfigurationError):
        Target("toy-funding", location="not.a.region")
    assert Target("toy-funding").location == "global"


class Unavailable(BaseLlm):
    model: str = "unavailable"

    async def generate_content_async(self, llm_request, stream=False):
        raise TimeoutError("simulation")
        yield LlmResponse()


def test_no_silent_fallback_if_inference_fails():
    with pytest.raises(TimeoutError):
        asyncio.run(evaluate(SUITE.cases[0], Unavailable(), live=False))
