# How GrantMatch handles a request

[Quick start](../README.md#run-the-demo-without-credentials) · [Run evaluations](evaluation.md) · [Demo walkthrough](demo.md)

The design separates three decisions: what the user asked, what the rules permit and what the user should see first. Only the first and third can involve models. The [catalog](../grantmatch/catalog.py) and [screening algorithm](../grantmatch/scoring.py) determine the facts.

## Tool and interface design

The [command-line interface](../grantmatch/__main__.py) accepts an interactive session or a sequence of quoted turns. For example, these three inputs share one session:

```bash
python -m grantmatch 'match spark 12000' 'what if 8000' 'why G02'
```

The [navigator](../grantmatch/agent.py) exposes [nine ADK function tools](../grantmatch/tools.py). The command parser can select all nine. The hosted interpreter sees only six read-only tools. ADK supplies `ToolContext`; the model cannot provide session state as a tool argument.

| Tool | Input | Effect | Hosted model can request it? |
| --- | --- | --- | --- |
| `find_grants` | Applicant ID and optional amount | Ask for a missing amount or set an active request and rank grants | No |
| `explore_grants` | Applicant ID and amount | Compare a named applicant without switching the active one | Yes |
| `preview_budget` | Amount | Return gained and lost grants relative to the active request | Yes |
| `explain_grant` | Grant ID | Check the current budget and return reasons and evidence | Yes |
| `save_grant` | Grant ID | Recheck eligibility and add the ID once to the shortlist | No |
| `show_shortlist` | None | List saved IDs | Yes |
| `recall_decisions` | Search words | Search remembered decisions from this and earlier sessions | Yes |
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

The tool resolves the active applicant and budget from session state. A preview cannot alter either. The agents exchange evidence through `temp:` keys that last only for the current invocation.

### Compact the history

A hosted interpreter never receives earlier prompts or replies. The [context module](../grantmatch/context.py) replaces the transcript with a typed summary, sent as a separate message before the current question:

```json
{"session_summary": {
  "active": {"applicant_id": "spark", "amount": 12000, "saved": ["G01"]},
  "recent": [{"action": "match", "status": "ok", "applicant_id": "spark", "amount": 12000, "ranked": ["G01", "G04"], "saved": []}],
  "earlier": {"turns": 9, "actions": {"match": 5, "why": 4}, "grants": ["G02"], "amounts": [8000, 12000]}
}}
```

`active` is the committed selection. `recent` holds the outcome of the last four turns in full, so a follow-up such as “the second one” can be resolved to a listed ID. Everything older is folded into `earlier`: a turn count, a count per action, the grants explained and the last six distinct amounts. The summary holds catalog IDs, enumerated values and whole numbers only, never free text, and it is rebuilt from the session's tool results on each request. In the [compaction test](../tests/test_context.py), the summary after 160 turns is under 700 characters and within 60 characters of its size after 8 turns.

### Remember decisions across sessions

The [decision memory](../grantmatch/memory.py) is an ADK `BaseMemoryService` over a small vector store. After a turn that commits a budget, saves a grant or resets, the runtime consolidates the session into notes: one for the request and one per shortlisted grant. Consolidation replaces that session's earlier notes, so memory follows a changed budget, a pruned shortlist or a reset. Notes are written from catalog facts and session state, never from what the user typed.

Consolidation runs in the background. The reply returns first; the next turn, or the end of the conversation, waits for the pending write. A failed write is reported as a `memory` trace event and never fails a turn.

`recall WORDS` searches the notes of every session for the same user:

```bash
python -m grantmatch --store grantmatch.db --session spring 'match spark 8000' 'save G02'
python -m grantmatch --store grantmatch.db --session autumn 'recall robotics'
```

The second command runs in a different session and lists the G02 decision from `spring`. Each note is stored as a 2,048-dimension vector and ranked by cosine similarity; a query returns at most three notes that score 0.1 or more. The default embedding is signed feature hashing of words. It is deterministic and offline, and it is **lexical**: `robotics` matches “Robotics”, not “machines”. `DecisionMemory` accepts another embedding function for a learned model; none ships with the project. Without `--store`, memory lasts for one process. `adk run` uses ADK's own runner, which has no decision memory. The [memory tests](../tests/test_memory.py) cover ranking, isolation by user, consolidation after changes and the background write.

The store is local by design, not Vertex AI Search, the RAG Engine or Memory Bank. The project must run and be tested with no account or network, and each hosted option needs a provisioned resource and a paid call per write and per search. The data is a few short notes per session. ADK's hosted memory services also ingest a session's events instead of a derived note, so the user's words would leave the machine, and the ADK memory interface has no call to retract a note that a later decision supersedes. The price is lexical matching, which suits eight fictional grants and would not suit a real catalog. `recall_decisions` only calls ADK's `search_memory`, so another `BaseMemoryService` can replace the local store.

### Cache the static context

For hosted models, the runtime sets ADK's `ContextCacheConfig`, so ADK can reuse a Gemini context cache for the instruction and tool declarations. Each request keeps that static part first and the session summary and question last. ADK creates a cache only when a request reaches Gemini's 4,096-token minimum, and a cache pays off only for a prefix that many requests share. Here that prefix is the instruction and tool declarations, roughly 700 tokens at four characters each. GrantMatch fetches no documents: the catalog is eight fictional grants held in code. So **no cache is created today**, and ADK documents that the setting has no effect on models without explicit caching, such as Gemini 4. A catalog of hundreds of grants, or long funder guidelines kept in the instruction, would cross the minimum. The [adapter test](../tests/test_vertex_adapter.py) checks that a small request is sent uncached and that no cache is requested.

### Keep a session between runs

Pass `--store FILE` to keep the session in a local SQLite file through ADK's `SqliteSessionService`:

```bash
python -m grantmatch --store grantmatch.db 'match spark 12000' 'save G01'
python -m grantmatch --store grantmatch.db saved
```

The second process resumes the `default` session and lists G01. The committed applicant, budget and shortlist survive, and so does a pending budget question. A preview still commits nothing, and `temp:` keys are never stored. The CLI reports `resumed` or `new` on standard error.

`--session NAME` selects another session in the same file. A name has 1 to 32 lowercase letters, digits or hyphens. Sessions never share a shortlist. `--demo` always starts fresh and rejects `--store`.

The file contains the working state, the decision memory and the transcript, including the text you typed after redaction. Keep it private; Git ignores `*.db` files. Delete the file to erase it. A model never receives stored turns, only the compacted summary. The [restart tests](../tests/test_persistence.py) cover resumed state, separate names and unreadable files.

## Remove personal details

Every input passes through the [privacy module](../grantmatch/privacy.py) before anything else sees it. Local detectors replace email addresses, phone numbers, payment card numbers, US Social Security numbers and IP addresses with their type in brackets:

```bash
python -m grantmatch 'Email jo@example.org about G02'
```

The session transcript, the memory search, the logs and any hosted model receive `Email [EMAIL_ADDRESS] about G02`. The reply carries a `redacted` count per type, and the CLI reports `Removed before processing: EMAIL_ADDRESS ×1.` on standard error. A card number must pass its checksum and an address its numeric ranges, so budgets, dates and grant IDs are left alone. The detectors are patterns: they do not find names or postal addresses.

`--dlp-project PROJECT` adds a second pass through Cloud DLP's `content:deidentify` method for the same five types. The local pass runs first, so what it finds never leaves the machine. Each turn makes one paid request with your local user credentials. If the request fails, the turn stops before anything is stored or sent to a model. The [privacy tests](../tests/test_privacy.py) exercise this path with a stand-in transport. It has **not** been run against the live service by the author.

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
| Orchestrator | Compacted session summary, current question and read-only schemas | One validated tool and arguments. The tool generates the screen. |
| Discovery, Eligibility and Strategy | Each sees its own [candidate evidence](../grantmatch/evidence.py), structured facts and topic labels | ADK `ParallelAgent` runs the three roles concurrently. Each selects one allowed card ID and writes its own temporary key. |
| Critique | Three selections and the screen | Select a caution and approve or veto. A veto stops the report stage. |
| Report | Four approved statements | Return a permutation of the four roles, with no missing or repeated role. |
| Brief writer | Validated tool facts and, if approved, the ordered panel | Render canonical sentences. No model-supplied prose becomes a funding fact. |

An evidence card is a short statement produced by Python from the catalog and the tool result. The [handoff validator](../grantmatch/handoff.py) rejects duplicate JSON keys, wrong-role choices, extra fields and invalid orders. [Response handling](../grantmatch/responses.py) accepts one complete, visible answer and ignores auxiliary text. A partial chunk cannot execute an extra tool. A malformed specialist choice withholds the panel but preserves the factual brief. A provider exception stops the turn; later stages do not run. Parallel branches finish cleanup before the error propagates.

The single navigator allows one model call and 30 seconds per turn. Team mode allows six calls and 125 seconds per turn. The optional judge runs separately, with its own timeout. [Team tests](../tests/test_team.py) use a concurrency barrier, simulated timeouts, vetoes and a mock transport to exercise these boundaries.

## Read a trace

Use `--json` for one reply per line on standard output and `--trace` for structured log records on standard error. Run this offline from the project root:

```bash
python -m grantmatch --json --trace 'match spark 12000' 'why G02'
```

The [log module](../grantmatch/logs.py) sends each event through Python's `logging` with the JSON handler from the Cloud Logging library, so every record is one JSON object with a severity. The first turn produces records like these. The example shortens the trace ID, rounds elapsed times and omits the handler's standard `logging.googleapis.com/...` fields:

```jsonl
{"trace_id":"turn-1","tool":"find_grants","origin":"command","accepted":true,"stage":"route","agent":"GrantNavigator","elapsed_ms":140,"message":"turn.route","severity":"INFO"}
{"trace_id":"turn-1","tool":"find_grants","status":"ok","action":"match","eligible":2,"excluded":6,"stage":"tool","agent":"GrantNavigator","elapsed_ms":142,"message":"turn.tool","severity":"INFO"}
{"trace_id":"turn-1","stage":"brief","agent":"BriefWriter","status":"ok","action":"match","elapsed_ms":143,"message":"turn.brief","severity":"INFO"}
```

Group events by `trace_id`. `elapsed_ms` measures time since the turn started; **do not sum it**. Each specialist's `duration_ms` measures its own work. A complete team answer has `route`, `tool`, five `analysis` events and `brief`. The first three analyses can arrive in any order. `review: withheld` indicates a rejected handoff. An `error` event has severity `ERROR` and reports the error type without borrowing another agent's token count or success status. A `brief` event carries `redactions` when personal details were removed from the input.

The handler also writes `logging.googleapis.com/trace` and `logging.googleapis.com/spanId`. They are empty unless `--otel` is active; then they hold the OpenTelemetry IDs of the turn, so a log record can be joined to its span. The source location is a path inside the package, never an installation path. The [log tests](../tests/test_logs.py) check the format, the join and the absence of local paths.

`origin: model` identifies the interpretation path, which replay can also exercise. For live evidence, check the evaluation mode, returned model versions and positive provider token counts. Trace records omit prompts, arguments, answers and session IDs. The application writes local records, not a hosted dashboard. Third-party debug logs may contain more information; never publish those logs.

## Export OpenTelemetry spans

`--trace` records are GrantMatch's own compact log. For standard tooling, `--otel` exports OpenTelemetry spans as well or instead. Run this offline from the project root:

```bash
python -m grantmatch --otel console 'match spark 12000'
```

`console` writes one JSON span per line to standard error. Each turn is one trace. GrantMatch adds the root span, and ADK's own spans nest beneath it:

```text
grantmatch.turn
├── invocation
│   └── invoke_agent GrantMatch
│       ├── invoke_agent GrantNavigator
│       │   └── call_llm
│       │       └── generate_content local-command-grammar
│       │           └── execute_tool find_grants
│       └── invoke_agent BriefWriter
└── grantmatch.memory.consolidate
```

The root span records `grantmatch.mode`, `grantmatch.action` and `grantmatch.status`, and `grantmatch.redactions` when personal details were removed. Its `grantmatch.invocation_id` equals the `trace_id` field of the `--trace` records, so you can join the two views. A failed turn has an error status and an `error.type` attribute. `grantmatch.memory.consolidate` appears after a turn that changes the selection; it covers the background memory write and can end after the root span.

`--otel otlp` sends the same spans over OTLP/HTTP. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to your collector first; there is no default destination.

Spans leave out what you typed. The [export module](../grantmatch/telemetry.py) sets `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` unless you set that variable yourself, so ADK omits prompts, tool arguments and tool results. It also removes exception messages and stack traces from ADK's spans and keeps only the exception type. Spans do include the session ID, agent, tool and model names, tool descriptions and timings. With a store, the session ID is the name you chose. Send spans only to a collector you trust. The [span tests](../tests/test_telemetry.py) run the CLI against both exporters and a failing model.
