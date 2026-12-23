# How GrantMatch handles a request

[Quick start](../README.md#run-the-demo-without-credentials) · [Run evaluations](evaluation.md) · [Demo walkthrough](demo.md)

The design separates three decisions: what the user asked, what the rules permit and what the user should see first. Only the first and third can involve models. The [catalog](../grantmatch/catalog.py) and [screening algorithm](../grantmatch/scoring.py) determine the facts.

## Tool and interface design

The [command-line interface](../grantmatch/__main__.py) accepts an interactive session or a sequence of quoted turns. For example, these three inputs share one session:

```bash
python -m grantmatch 'match spark 12000' 'what if 8000' 'why G02'
```

The [navigator](../grantmatch/agent.py) exposes [eight ADK function tools](../grantmatch/tools.py). The command parser can select all eight. The hosted interpreter sees only five read-only tools. ADK supplies `ToolContext`; the model cannot provide session state as a tool argument.

| Tool | Input | Effect | Hosted model can request it? |
| --- | --- | --- | --- |
| `find_grants` | Applicant ID and optional amount | Ask for a missing amount or set an active request and rank grants | No |
| `explore_grants` | Applicant ID and amount | Compare a named applicant without switching the active one | Yes |
| `preview_budget` | Amount | Return gained and lost grants relative to the active request | Yes |
| `explain_grant` | Grant ID | Check the current budget and return reasons and evidence | Yes |
| `save_grant` | Grant ID | Recheck eligibility and add the ID once to the shortlist | No |
| `show_shortlist` | None | List saved IDs | Yes |
| `reset_session` | None | Clear the working selection, pending question and shortlist | No |
| `guide` | Optional invalid-input flag | Show valid commands or decline an unsupported request | Yes, for a decline |

The supported applicant IDs are `spark`, `moss` and `tide`. Grant IDs run from `G01` to `G08`. Use whole dollars from 1 to 1,000,000. The [parser](../grantmatch/planner.py) accepts at most 240 characters and matches the entire command. A trailing question mark is accepted on read commands only: `saved?` lists the shortlist, but `match spark 8000?` and `reset?` are declined, so a question never changes the selection. The local `BaseLlm` adapter implements a grammar, not a trained model.

Each reply includes `action`, `status` and `text`. Status values distinguish `ok`, `needs_input`, `invalid` and `no_match`. A successful explanation may have `status: ok` and `eligible: false`: the check succeeded and the grant failed a rule.

## Context and memory

The [runtime](../grantmatch/runtime.py) creates one ADK session per conversation and serializes overlapping turns in that conversation. By default the session lives in memory. The following example shows why a preview and a commitment use different tools:

| Turn | Pending applicant | Active request after the turn | Shortlist |
| --- | --- | --- | --- |
| `match spark` | Spark | None | Empty |
| `12000` | None | Spark, $12,000 | Empty |
| `save G01` | None | Spark, $12,000 | G01 |
| `what if 8000` | None | Spark, $12,000 | G01 |
| `save G02` | None | Spark, $12,000 | G01; G02 fails the active budget check |
| `match spark 8000` | None | Spark, $8,000 | G01 |
| `save G02` | None | Spark, $8,000 | G01, G02 |
| `match spark 12000` | None | Spark, $12,000 | G01; G02 no longer qualifies |
| `match tide 8000` | None | Tide, $8,000 | Empty |

`reset` clears those working values, not the session transcript. Without a store, ending the CLI session discards its state. The [conversation tests](../tests/test_scenarios.py) replay the state transitions. [Isolation tests](../tests/test_agent.py) exercise separate sessions and concurrent saves.

For a live free-form request, the navigator gets the current question, its instructions and the read-only tool declarations. The tool resolves the active applicant and budget from session state. A preview cannot alter either. The agents exchange evidence through `temp:` keys that last only for the current invocation.

### Keep a session between runs

Pass `--store FILE` to keep the session in a local SQLite file through ADK's `SqliteSessionService`:

```bash
python -m grantmatch --store grantmatch.db 'match spark 12000' 'save G01'
python -m grantmatch --store grantmatch.db saved
```

The second process resumes the `default` session and lists G01. The committed applicant, budget and shortlist survive, and so does a pending budget question. A preview still commits nothing, and `temp:` keys are never stored. The CLI reports `resumed` or `new` on standard error.

`--session NAME` selects another session in the same file. A name has 1 to 32 lowercase letters, digits or hyphens. Sessions never share a shortlist. `--demo` always starts fresh and rejects `--store`.

The file contains the working state and the transcript, including the text you typed. Keep it private; Git ignores `*.db` files. Delete the file to erase it. GrantMatch keeps no profile across sessions and has no semantic memory. A model still sees only the current question, never stored turns. The [restart tests](../tests/test_persistence.py) cover resumed state, separate names and unreadable files.

## Eligibility and ranking

The screening engine applies the same rules whether the user runs the local demo or calls a model:

1. Reject a grant if it has closed, excludes the applicant's region or organization type, or falls outside the requested amount. Funding limits and the closing day are inclusive. Return every failing reason, not just the first.
2. Give an excluded grant zero points. For an eligible grant, start at 40 points and add 15 per shared theme. The fictional applicants have four themes each, so the maximum is 100.
3. Sort eligible grants by descending fit, then by earliest deadline and finally grant ID. A fit score is not a probability of success.
4. For each excluded grant, try the nearest amount in its permitted range. Recheck **all** rules. Suggest the smallest change that improves on the best current score. Break equal-distance ties by fit, deadline and ID.

For Spark at $12,000, G01 shares two themes and scores 70. G02 shares four but fails its $8,000 cap. A request for $8,000 makes G02 eligible at 100. A budget change never reopens the expired G03. [Boundary tests](../tests/test_scoring.py) and an [independent search of budget boundaries](../tests/test_alternatives.py) check these rules.

## Orchestration and failure handling

The [single navigator](../grantmatch/agent.py) uses `SequentialAgent` to run the navigator and then `BriefWriter`. The [team workflow](../grantmatch/team.py) inserts a conditional review between them. A free-form grant exploration, budget preview or explanation can trigger a full review, including a valid no-match result. Help, missing context, shortlist reads and declines skip it. Explicit local commands skip hosted inference even in team mode.

The team makes these decisions:

| Stage | Information available | Output and check |
| --- | --- | --- |
| Orchestrator | Current question and read-only schemas | One validated tool and arguments. The tool generates the screen. |
| Discovery, Eligibility and Strategy | Each sees its own [candidate evidence](../grantmatch/evidence.py), structured facts and topic labels | ADK `ParallelAgent` runs the three roles concurrently. Each selects one allowed card ID and writes its own temporary key. |
| Critique | Three selections and the screen | Select a caution and approve or veto. A veto stops the report stage. |
| Report | Four approved statements | Return a permutation of the four roles, with no missing or repeated role. |
| Brief writer | Validated tool facts and, if approved, the ordered panel | Render canonical sentences. No model-supplied prose becomes a funding fact. |

An evidence card is a short statement produced by Python from the catalog and the tool result. The [handoff validator](../grantmatch/handoff.py) rejects duplicate JSON keys, wrong-role choices, extra fields and invalid orders. [Response handling](../grantmatch/responses.py) accepts one complete, visible answer and ignores auxiliary text. A partial chunk cannot execute an extra tool. A malformed specialist choice withholds the panel but preserves the factual brief. A provider exception stops the turn; later stages do not run. Parallel branches finish cleanup before the error propagates.

The single navigator allows one model call and 30 seconds per turn. Team mode allows six calls and 125 seconds per turn. The optional judge runs separately, with its own timeout. [Team tests](../tests/test_team.py) use a concurrency barrier, simulated timeouts, vetoes and a mock transport to exercise these boundaries.

## Read a trace

Use `--json` for one reply per line on standard output and `--trace` for structured events on standard error. Run this offline from the project root:

```bash
python -m grantmatch --json --trace 'match spark 12000' 'why G02'
```

The first turn produces events like these. The example shortens the trace ID and rounds elapsed times:

```jsonl
{"trace_id":"turn-1","tool":"find_grants","origin":"command","accepted":true,"stage":"route","agent":"GrantNavigator","elapsed_ms":140}
{"trace_id":"turn-1","tool":"find_grants","status":"ok","action":"match","eligible":2,"excluded":6,"stage":"tool","agent":"GrantNavigator","elapsed_ms":142}
{"trace_id":"turn-1","stage":"brief","agent":"BriefWriter","status":"ok","action":"match","elapsed_ms":143}
```

Group events by `trace_id`. `elapsed_ms` measures time since the turn started; **do not sum it**. Each specialist's `duration_ms` measures its own work. A complete team answer has `route`, `tool`, five `analysis` events and `brief`. The first three analyses can arrive in any order. `review: withheld` indicates a rejected handoff. An `error` event reports the error type without borrowing another agent's token count or success status.

`origin: model` identifies the interpretation path, which replay can also exercise. For live evidence, check the evaluation mode, returned model versions and positive provider token counts. Custom trace records omit prompts, arguments, answers and session IDs. The application emits local events, not a hosted dashboard. Third-party debug logs may contain more information; never publish those logs.

## Export OpenTelemetry spans

`--trace` events are GrantMatch's own compact log. For standard tooling, `--otel` exports OpenTelemetry spans as well or instead. Run this offline from the project root:

```bash
python -m grantmatch --otel console 'match spark 12000'
```

`console` writes one JSON span per line to standard error. Each turn is one trace. GrantMatch adds the root span, and ADK's own spans nest beneath it:

```text
grantmatch.turn
└── invocation
    └── invoke_agent GrantMatch
        ├── invoke_agent GrantNavigator
        │   └── call_llm
        │       └── generate_content local-command-grammar
        │           └── execute_tool find_grants
        └── invoke_agent BriefWriter
```

The root span records `grantmatch.mode`, `grantmatch.action` and `grantmatch.status`. Its `grantmatch.invocation_id` equals the `trace_id` field of the `--trace` events, so you can join the two views. A failed turn has an error status and an `error.type` attribute.

`--otel otlp` sends the same spans over OTLP/HTTP. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to your collector first; there is no default destination.

Spans leave out what you typed. The [export module](../grantmatch/telemetry.py) sets `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` unless you set that variable yourself, so ADK omits prompts, tool arguments and tool results. It also removes exception messages and stack traces from ADK's spans and keeps only the exception type. Spans do include the session ID, agent, tool and model names, tool descriptions and timings. With a store, the session ID is the name you chose. Send spans only to a collector you trust. The [span tests](../tests/test_telemetry.py) run the CLI against both exporters and a failing model.
