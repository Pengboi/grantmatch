"""Explicit replay or user-run Vertex AI regression. No network fallback in either direction."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import AsyncExitStack
from hashlib import sha256
from math import ceil
from pathlib import Path

from google.genai.errors import APIError

from grantmatch.vertex import DEFAULT_MODEL, ConfigurationError, Target, vertex_planner

from .golden import DATASET, ReplayModel, Suite, evaluate


def load_replay(path: Path, cases) -> ReplayModel:
    records = json.loads(path.read_text(encoding="utf-8"))
    predictions = {record["prompt"]: record for record in records}
    if len(predictions) != len(records) or any(case.prompt not in predictions for case in cases):
        raise ValueError("Each evaluation prompt needs one recorded prediction.")
    return ReplayModel(predictions=predictions)


def summarize(rows: list[dict], live: bool, target: Target | None) -> dict:
    issue_counts = Counter(x for row in rows for x in row["issues"])
    times = sorted(row["elapsed_ms"] for row in rows if row["elapsed_ms"] is not None)
    return {
        "mode": "vertex" if live else "replay",
        "dataset": sha256(DATASET.read_bytes()).hexdigest(),
        "model": target.model if target else None,
        "location": target.location if target else None,
        "cases": len(rows),
        "passed": sum(not row["issues"] for row in rows),
        "issues": dict(issue_counts),
        "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
        "tokens": sum(row["tokens"] or 0 for row in rows) if live else None,
        "results": rows,
    }


def regressions(report: dict, previous: dict) -> list[str]:
    """Only compare like-for-like prompts and execution modes; model upgrades are allowed."""
    if any(report[k] != previous[k] for k in ("mode", "dataset", "cases")):
        raise ValueError("Baseline must use the same mode, dataset and selection.")
    before = {row["id"]: row["issues"] for row in previous["results"]}
    if set(before) != {row["id"] for row in report["results"]}:
        raise ValueError("Baseline case IDs differ.")
    return [row["id"] for row in report["results"] if row["issues"] and not before[row["id"]]]


async def run(args) -> int:
    suite = Suite.load()
    cases = suite.cases[:1] if args.smoke else suite.cases
    live = args.vertex_project is not None
    target = (
        Target(args.vertex_project, args.model or DEFAULT_MODEL, args.location) if live else None
    )
    previous = json.loads(args.baseline.read_text()) if args.baseline else None
    if previous is not None:
        # Reject a mismatched baseline before spending any inference calls.
        empty = [{"id": c.id, "issues": [], "elapsed_ms": None, "tokens": None} for c in cases]
        regressions(summarize(empty, live, target), previous)
    async with AsyncExitStack() as stack:
        if target:
            print(
                f"Vertex AI · {target.model} · {target.location} · at most {len(cases)} generation requests. Charges may apply.",
                file=sys.stderr,
            )
            model = await stack.enter_async_context(vertex_planner(target))
        else:
            print("Recorded predictions only. No hosted inference.", file=sys.stderr)
            model = load_replay(args.replay, cases)
        rows = []
        for case in cases:
            try:
                row = await evaluate(case, model, live=live)
            except Exception:
                print(
                    f"Stopped at {case.id}; completed {len(rows)}/{len(cases)} cases.",
                    file=sys.stderr,
                )
                raise
            rows.append(row)
            verdict = ", ".join(row["issues"]) or "PASS"
            print(f"{case.id:44} {verdict}", flush=True)
            if args.smoke or row["issues"]:
                print(f"  Tool: {row['actual_tool']} (expected {row['expected_tool']})")
            if live and any(
                key in row["issues"]
                for key in ("no_inference", "missing_provider_evidence", "provider_mismatch")
            ):
                print(
                    "Stopped: could not verify a Vertex model response. No fallback was used.",
                    file=sys.stderr,
                )
                return 2
    report = summarize(rows, live, target)
    if previous is not None:
        report["regressions"] = regressions(report, previous)
        print("New failures:", ", ".join(report["regressions"]) or "none")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
    print(f"{report['mode']}: {report['passed']}/{len(rows)} passed; p95 {report['p95_ms']} ms")
    if live:
        print(
            f"Provider tokens: {report['tokens']}; returned model versions: {sorted({r['model_version'] for r in rows if r['model_version']})}"
        )
    return 0 if report["passed"] == len(cases) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vertex-project", help="Explicit project for live inference and quota")
    source.add_argument("--replay", type=Path, help="Recorded predictions; no hosted model calls")
    parser.add_argument("--model", help=f"Public Gemini model ID (default {DEFAULT_MODEL})")
    parser.add_argument("--location", default="global")
    parser.add_argument("--smoke", action="store_true", help="Run just the first case")
    parser.add_argument(
        "--report", type=Path, help="New JSON file; existing reports are never replaced"
    )
    parser.add_argument("--baseline", type=Path, help="Prior JSON report for comparison")
    args = parser.parse_args()
    if args.replay and (args.model or args.location != "global"):
        parser.error("Model and location apply only to live Vertex AI runs.")
    if args.report and args.report.exists():
        parser.error("Report already exists. Choose a fresh output path.")
    try:
        return asyncio.run(run(args))
    except ConfigurationError as exc:
        print(f"Setup: {exc}", file=sys.stderr)
    except APIError as exc:
        print(
            f"Vertex request stopped (HTTP {exc.code}). Check the account, model, location, API access and quota.",
            file=sys.stderr,
        )
    except (TimeoutError, OSError) as exc:
        print(f"Run stopped: {type(exc).__name__}. Check connectivity and paths.", file=sys.stderr)
    except Exception as exc:
        # SDK errors may include authorization or response details. Never print those.
        print(
            f"Run stopped: {type(exc).__name__}. Check the input file or local user ADC and project settings. No fallback was used.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
