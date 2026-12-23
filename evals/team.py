"""Score the six-role workflow independently from the single-navigator baseline."""

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from grantmatch.brief import render
from grantmatch.catalog import APPLICANTS, AS_OF, GRANTS
from grantmatch.evidence import build_cards
from grantmatch.roles import ROLES, load_models
from grantmatch.runtime import Conversation
from grantmatch.scoring import BASE_ELIGIBLE_SCORE, TAG_MATCH_POINTS
from grantmatch.team import SPECIALISTS, needs_panel
from grantmatch.vertex import ConfigurationError, provider_error, vertex_models

from .golden import Case, ReplayModel, Suite, failed_checks, matches_version, session_state
from .judge import judge
from .run import regressions

CASES = Path(__file__).with_name("team_cases.json")
RECORDING = Path(__file__).with_name("team_recorded.json")


class RecordedChoice(BaseLlm):
    """Re-inject a selected card or editorial order. No provider metadata is synthesized."""

    output: dict

    async def generate_content_async(self, llm_request, stream=False):
        if not self.output:
            raise ValueError("Unexpected call to a role absent from the recording")
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=json.dumps(self.output))])
        )


def replay_team(record: dict) -> dict[str, BaseLlm]:
    team = {
        role: RecordedChoice(model="replay-" + role, output=record.get(role, {}))
        for role in ROLES[1:]
    }
    team["orchestrator"] = ReplayModel(predictions={record["prompt"]: record["orchestrator"]})
    return team


def judge_evidence(result: dict) -> dict:
    """Supply independent catalog facts, not a second copy of the model's prose.

    The brief includes names, deadlines and document requirements not returned
    by the screening tools. A why response is scoped to just one grant.
    """
    ids = (
        [result["grant_id"]]
        if result["action"] == "why"
        else [*result["ranked"], *result["excluded"]]
    )
    return {
        "as_of": AS_OF.isoformat(),
        "applicant": asdict(APPLICANTS[result["applicant_id"]]),
        "grants": {
            key: {**asdict(GRANTS[key]), "deadline": GRANTS[key].deadline.isoformat()}
            for key in ids
        },
        "eligibility": "Region and applicant kind must be allowed. Amount bounds and deadlines are inclusive.",
        "fit": {
            "if_excluded": 0,
            "eligible_base": BASE_ELIGIBLE_SCORE,
            "per_shared_tag": TAG_MATCH_POINTS,
        },
        "session": "Preview and exploration do not change the current request. Only match commits a new one.",
    }


def team_checks(case, calls, trace, reply, unchanged, *, live):
    # Reuse the same tool, facts, visible text and state rubric as the original suite.
    core = [event for event in trace if event["stage"] != "analysis"]
    issues = failed_checks(case, calls, core, reply, unchanged, live=live)
    requested = needs_panel(case.expect)
    stages = [event["stage"] for event in trace]
    if stages != ["route", "tool"] + (["analysis"] * 5 if requested else []) + ["brief"]:
        issues.append("team_trajectory")
    if len({event["trace_id"] for event in trace}) != 1:
        issues.append("mixed_invocations")
    generations = [event for event in trace if event.get("origin") == "model"]
    roles = [event["agent"] for event in generations]
    brief, separator, panel = reply["text"].partition("\n\n")
    if brief != render(reply):
        issues.append("brief_mismatch")
    if requested:
        if (
            roles[:1] != ["orchestrator"]
            or len(roles) != 6
            or set(roles[1:4]) != set(SPECIALISTS)
            or roles[4:] != ["critique", "report"]
        ):
            issues.append("handoff_order")
        if reply.get("review") != "complete":
            issues.append("review_incomplete")
        elif needs_panel(reply):
            cards = build_cards(reply)
            lines = panel.split("\n")
            if len(lines) != len(cards):
                issues.append("panel_length")
            for role, options in cards.items():
                allowed = {f"{role.capitalize()}: {text}" for text in options.values()}
                if sum(line in allowed for line in lines) != 1:
                    issues.append("evidence:" + role)
    elif roles != ["orchestrator"] or "review" in reply or separator:
        issues.append("unnecessary_review")
    for event in generations:
        role = event["agent"]
        if not event["accepted"]:
            issues.append("rejected:" + role)
        if live and (not event.get("model_version") or (event.get("tokens") or 0) <= 0):
            issues.append("missing_usage:" + role)
        elif live and not matches_version(event.get("requested_model", ""), event["model_version"]):
            issues.append("provider_mismatch:" + role)
    return issues


async def evaluate_team(case: Case, models: dict, *, live: bool, grader=None, show=False) -> dict:
    events = []
    async with Conversation(team=models, trace=events.append) as chat:
        for setup in case.setup:
            events.clear()
            result = await chat.send(setup)
            if result["status"] != "ok" or any(e.get("origin") == "model" for e in events):
                raise RuntimeError("Setup must be successful and use only local commands")
        before = await session_state(chat)
        events.clear()
        result = await chat.send(case.prompt)
        issues = team_checks(
            case, chat.last_calls, events, result, before == await session_state(chat), live=live
        )
    if show:
        print(result["text"])
    generations = [event for event in events if event.get("origin") == "model"]
    metrics = [
        {
            k: e[k]
            for k in (
                "agent",
                "requested_model",
                "model_version",
                "tokens",
                "elapsed_ms",
                "duration_ms",
                "accepted",
            )
            if k in e
        }
        for e in generations
    ]
    if show:
        for event in metrics:
            print(
                " ",
                event["agent"],
                event.get("model_version", event["requested_model"]),
                event.get("tokens", "—"),
                "tokens",
            )
    row = {
        "id": case.id,
        "issues": issues,
        "expected_tool": case.tool,
        "actual_tool": events[0]["tool"],
        "elapsed_ms": events[-1]["elapsed_ms"],
        "calls": metrics,
        "tokens": sum((e.get("tokens") or 0) for e in generations) if live else None,
    }
    # The optional judge sees synthetic facts and the answer, never gold labels.
    if grader is not None and not issues and result.get("review") == "complete":
        reviewed = {**result, "evidence": judge_evidence(result)}
        row["judge"] = await judge(grader, case.prompt, reviewed)
        if live and not matches_version(grader.model, row["judge"]["model_version"]):
            issues.append("provider_mismatch:judge")
        if show:
            print("  judge", row["judge"]["model_version"], row["judge"]["tokens"], "tokens")
    return row


async def run(args) -> int:
    suite = Suite.load(CASES)
    cases = suite.cases[:1] if args.smoke else suite.cases
    live = not args.replay
    names = load_models(args.config, args.model) if live else {}
    if not args.judge:
        names.pop("judge", None)
    elif names["judge"] in (names[r] for r in ROLES):
        raise ConfigurationError("Choose a distinct judge in the TOML configuration.")
    report = {
        "mode": "team-vertex" if live else "team-replay",
        "dataset": sha256(CASES.read_bytes()).hexdigest(),
        "cases": len(cases),
        "models": names,
        "location": args.location if live else None,
        "results": [{"id": c.id, "issues": []} for c in cases],
    }
    previous = None
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        try:
            regressions(report, previous)
            if args.judge != ("judge" in previous["models"]):
                raise ValueError("Judge setting differs")
        except (KeyError, ValueError) as exc:
            raise ConfigurationError(
                "Use a team baseline with the same mode, cases and judge setting."
            ) from exc
    rows = []
    async with AsyncExitStack() as stack:
        if live:
            print(
                f"Vertex AI · at most {len(cases) * (len(ROLES) + int(args.judge))} paid generations; no retries or fallback.",
                file=sys.stderr,
            )
            adapters = await stack.enter_async_context(
                vertex_models(args.vertex_project, args.location, names)
            )
            grader = adapters.pop("judge", None)
        else:
            print("Offline team replay. No live inference or judge.", file=sys.stderr)
            recorded = json.loads(RECORDING.read_text())
            grader = None
        for case in cases:
            models = adapters if live else replay_team(recorded[case.id])
            try:
                row = await evaluate_team(case, models, live=live, grader=grader, show=args.smoke)
            except Exception:
                print(
                    f"Interrupted at {case.id} ({len(rows)} prior cases completed).",
                    file=sys.stderr,
                )
                raise
            rows.append(row)
            verdict = ", ".join(row["issues"]) or "PASS"
            count = len(row["calls"])
            print(
                f"{case.id:36} {count} {'role' if count == 1 else 'roles'}   {verdict}", flush=True
            )
            if live and any(
                issue.startswith(("missing_usage:", "no_inference", "provider_mismatch:"))
                for issue in row["issues"]
            ):
                raise ConfigurationError(
                    "Stopped: could not verify the requested Vertex model and token usage."
                )
    total = sum(len(r["calls"]) for r in rows)
    judged = [r["judge"] for r in rows if "judge" in r]
    report.update(
        results=rows,
        passed=sum(not r["issues"] for r in rows),
        role_calls=total,
        judge_calls=len(judged),
        tokens=sum(r["tokens"] for r in rows) + sum(j["tokens"] for j in judged) if live else None,
    )
    if judged:
        report["judge_means"] = {
            k: round(sum(j[k] for j in judged) / len(judged), 2)
            for k in ("grounding", "actionability", "clarity")
        }
        print("Advisory judge (out of 2):", report["judge_means"])
    if previous:
        report["regressions"] = regressions(report, previous)
        print("New failures:", ", ".join(report["regressions"]) or "none")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(
        f"{report['mode']}: {report['passed']}/{len(rows)} passed; {total} role calls, {len(judged)} judge calls."
    )
    if live:
        print("Total provider tokens:", report["tokens"])
    return 0 if report["passed"] == len(cases) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vertex-project", help="Explicit project for paid inference and quota")
    source.add_argument(
        "--replay", action="store_true", help="Use the recorded synthetic team decisions offline"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one detailed screen, displaying the panel and roles",
    )
    parser.add_argument("--location", default="global")
    parser.add_argument("--model", help="Override the six application models, not the judge")
    parser.add_argument("--config", type=Path, help="Custom role TOML")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Add a separate paid quality check per successful full panel",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.replay and (args.judge or args.config or args.model or args.location != "global"):
        parser.error("Model options and judging are only available in Vertex mode.")
    if args.report and args.report.exists():
        parser.error("Choose a new report filename.")
    try:
        return asyncio.run(run(args))
    except ConfigurationError as exc:
        print(f"Setup: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"Team run stopped ({provider_error(exc)}). No fallback was used.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
