"""Run a scripted demo, one or more commands, or an interactive conversation."""

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from .roles import ROLES, load_models
from .runtime import DEFAULT_SESSION, Conversation
from .vertex import (
    DEFAULT_MODEL,
    ConfigurationError,
    Target,
    provider_error,
    vertex_models,
    vertex_planner,
)

DEMO = (
    "match spark",
    "12000",
    "why G02",
    "what if 8000",
    "why G02",
    "match spark 8000",
    "save G02",
    "saved",
)


async def run(args: argparse.Namespace) -> None:
    async with AsyncExitStack() as stack:
        model = team = redactor = trace = None
        if args.trace:
            from .logs import configure, turn_event

            configure()
            trace = turn_event
        if args.dlp_project is not None:
            from .privacy import dlp_redactor

            redactor = dlp_redactor(args.dlp_project)
        if args.team:
            mapping = load_models(args.config, args.model)
            targets = {role: mapping[role] for role in ROLES}
            team = await stack.enter_async_context(
                vertex_models(args.vertex_project, args.location, targets)
            )
        elif args.vertex_project is not None:
            target = Target(args.vertex_project, args.model or DEFAULT_MODEL, args.location)
            model = await stack.enter_async_context(vertex_planner(target))
        chat = await stack.enter_async_context(
            Conversation(
                model=model,
                team=team,
                trace=trace,
                store=args.store,
                session=args.session,
                redactor=redactor,
            )
        )
        if args.store is not None:
            state = "resumed" if chat.resumed else "new"
            print(f"Session “{chat.session_id}”: {state}.", file=sys.stderr)

        async def turn(command: str) -> None:
            reply = await chat.send(command)
            if removed := reply.get("redacted"):
                kinds = ", ".join(f"{kind} ×{count}" for kind, count in sorted(removed.items()))
                print(f"Removed before processing: {kinds}.", file=sys.stderr)
            print(json.dumps(reply) if args.json else reply["text"])

        if args.demo or args.commands:
            for command in DEMO if args.demo else args.commands:
                if not args.json:
                    print(f"\n> {command}")
                await turn(command)
            return
        if not args.json:
            print("GrantMatch · Fictional data only. Type help or quit.")
        while True:
            try:
                command = input("> " if not args.json else "")
            except EOFError:
                return
            if command.strip().lower() in ("exit", "quit"):
                return
            await turn(command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commands", nargs="*", help="One quoted command per turn")
    parser.add_argument("--demo", action="store_true", help="Run the built-in story")
    parser.add_argument("--json", action="store_true", help="One JSON reply per line")
    parser.add_argument(
        "--trace", action="store_true", help="Write structured JSON turn logs to stderr"
    )
    parser.add_argument(
        "--otel",
        choices=("console", "otlp"),
        help="Export OpenTelemetry spans to stderr, or to OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    parser.add_argument(
        "--store", type=Path, help="Keep the session in this local SQLite file between runs"
    )
    parser.add_argument(
        "--session", help=f"Named session inside --store (default: {DEFAULT_SESSION})"
    )
    parser.add_argument(
        "--dlp-project",
        help="Also de-identify each input with Cloud DLP in this project. One paid request per turn",
    )
    parser.add_argument(
        "--vertex-project", help="Explicitly opt in to Vertex AI with user ADC and this project"
    )
    parser.add_argument("--location", default="global", help="Vertex AI location (default: global)")
    parser.add_argument(
        "--team",
        action="store_true",
        help="Opt in to six-role Vertex analysis. Up to six calls per question.",
    )
    parser.add_argument("--config", type=Path, help="Optional TOML role mapping for --team")
    parser.add_argument(
        "--model",
        help=f"Override the model for every active role (single navigator default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()
    if args.demo and args.commands:
        parser.error("Choose either --demo or commands.")
    if args.demo and args.store:
        parser.error("--demo always starts fresh. Use commands with --store.")
    if args.session is not None and not args.store:
        parser.error("--session requires --store.")
    if args.team and not args.vertex_project:
        parser.error(
            "--team requires an explicit --vertex-project. For local replay use python -m evals.team --replay."
        )
    if args.config and not args.team:
        parser.error("--config requires --team.")
    if args.model is not None and args.vertex_project is None:
        parser.error("--model requires --vertex-project; there is no implicit API key mode.")
    if args.vertex_project is not None:
        if args.demo:
            parser.error(
                "--demo is local only. Use python -m evals.run --smoke with --vertex-project instead."
            )
        print(
            f"Vertex AI enabled. Up to {6 if args.team else 1} paid generations per question. Fictional text only.",
            file=sys.stderr,
        )
    if args.dlp_project is not None:
        if args.demo:
            parser.error("--demo is local only and cannot use Cloud DLP.")
        print("Cloud DLP enabled. One paid inspection per turn.", file=sys.stderr)
    provider = None
    try:
        if args.otel:
            from .telemetry import configure

            provider = configure(args.otel)
        asyncio.run(run(args))
    except ConfigurationError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        print(
            f"Turn failed ({provider_error(exc)}). Try the offline --demo or inspect --trace.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    finally:
        if provider is not None:
            provider.shutdown()


if __name__ == "__main__":
    main()
