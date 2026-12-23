# GrantMatch

[![Test the synthetic agent](https://github.com/Pengboi/grantmatch/actions/workflows/ci.yml/badge.svg)](https://github.com/Pengboi/grantmatch/actions/workflows/ci.yml)

**AI in 5 Days · Agents for Good · Python Agent Development Kit (ADK)**

GrantMatch helps a community group decide whether to spend time writing a grant application. It checks eligibility, ranks the options, explains rejections and lets the group try a smaller request without changing its shortlist.

**The problem:** Spark Youth Lab needs $12,000 for a robotics program. The most relevant grant caps awards at $8,000. Should Spark change the project or look elsewhere?

**The decision:** Keep the $12,000 request and consider G01 first. If Spark can reduce scope or find another $4,000, G02 becomes eligible and ranks first. GrantMatch shows both options. It never changes the request on its own or submits an application.

All three applicants, eight grants, deadlines and dollar amounts are [fictional](grantmatch/catalog.py). The screening date is fixed at **April 1, 2030**. Use synthetic inputs only.

## Run the demo without credentials

Start in the root of the checkout. The tested setup uses Linux, Bash, Python 3.13, `venv` and `pip`. Installation needs access to a package index. Both demos run offline after installation:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt '.[dev]'
python -m grantmatch --demo
python -m evals.team --replay --smoke
```

The first demo runs eight turns and ends with `Shortlist: G02 · Youth Robotics Microgrant`. The second runs the six-role workflow with recorded choices and should end with `team-replay: 1/1 passed; 6 role calls, 0 judge calls.` Neither makes a live model call.

For a live run, follow [Vertex AI setup and cost limits](docs/evaluation.md#live-vertex-ai). The installed wheel includes the application and model settings. Run `python -m evals...` commands from the repository root because the datasets and evaluators live in the checkout.

## Try the budget decision yourself

Start an interactive session with `python -m grantmatch`, or run the offline ADK entry point with `adk run --no_use_local_storage grantmatch`. Enter one command at a time in the same session:

| Input | What to verify |
| --- | --- |
| `match spark` | The agent asks for the missing budget. |
| `12000` | G01 ranks first at 70/100. G02 fails the funding cap. |
| `why G02` | The agent cites the $8,000 limit and suggests a preview. |
| `what if 8000` | G02 now ranks first at 100/100. G01 remains eligible. |
| `why G02` | The agent still evaluates the original $12,000 request. |
| `match spark 8000` | This explicit command changes the active budget. |
| `save G02` then `saved` | The shortlist contains G02 once. Saving it does not submit an application. |
| `recall robotics` | The agent lists the remembered G02 decision. |
| `match tide 8000` | Changing applicants clears the shortlist. G06 qualifies on its closing day. |
| `match moss 1000000` | The agent reports no match instead of recommending an ineligible bid. |

Use `help` to list applicants, `reset` to clear the working selection, and `quit` to leave the Python CLI. A command that ends in `?` only reads: `saved?` lists the shortlist, but `match spark 8000?` is declined. See the [English demo walkthrough](docs/demo.md) for a short presentation sequence.

## Memory, privacy and traces

All four features below work offline and need no account:

```bash
python -m grantmatch --store grantmatch.db --session spring 'match spark 8000' 'save G02'
python -m grantmatch --store grantmatch.db --session autumn 'recall robotics'
python -m grantmatch 'Email jo@example.org about G02'
python -m grantmatch --trace --otel console 'match spark 12000'
```

- **Sessions and long-term memory.** `--store` keeps each named session in a local SQLite file. The second command runs in a different session and still finds the G02 decision: committed decisions are consolidated into a small vector store in the background, and `recall` searches it. Search is lexical, not neural.
- **Compacted context.** A hosted model never receives the transcript. It receives a typed summary that stays the same size as the session grows.
- **Personal details.** The third command removes the address before the input is stored, searched, logged or sent to a model, and reports `Removed before processing: EMAIL_ADDRESS ×1.`
- **Logs and traces.** `--trace` writes structured JSON log records through Python's `logging`. `--otel console` prints OpenTelemetry spans, and `--otel otlp` sends them to the collector named in `OTEL_EXPORTER_OTLP_ENDPOINT`. With both flags, each log record carries the trace and span IDs of its turn.

The store holds your redacted input, so keep it private. See [context and memory](docs/architecture.md#context-and-memory), [privacy](docs/architecture.md#remove-personal-details), [logs](docs/architecture.md#read-a-trace) and [span export](docs/architecture.md#export-opentelemetry-spans).

## Architecture

The agents interpret requests and choose what to emphasize. Python owns the funding rules, scores, deadlines and final wording. This separation prevents a strong thematic match from overriding an eligibility failure.

```mermaid
flowchart TD
    Q["User request"] --> P{"Explicit command?"}
    P -->|"Yes"| L["Local command parser"]
    P -->|"No, live mode"| O["Orchestrator: choose one read-only tool"]
    P -->|"No, offline mode"| H["Return help"]
    L --> T["ADK tool and deterministic checks"]
    O --> T
    T -->|"Command, short answer or single navigator"| B["Brief writer"]
    T -->|"Detailed team question"| F["Build verified evidence"]
    F --> D["Discovery"]
    F --> E["Eligibility"]
    F --> S["Strategy"]
    D --> C["Critique"]
    E --> C
    S --> C
    C -->|"Approved"| R["Report: order the evidence"]
    R --> B
    C -->|"Veto"| W["Withhold the panel"]
    W --> B
```

Discovery, Eligibility and Strategy run in parallel. The critic reviews all three choices. The report agent orders approved statements, and the brief writer renders them. The optional evaluation judge operates outside the user-facing workflow. See [how a turn works](docs/architecture.md) for the tool contracts, memory boundaries and failure paths.

## Evidence by assessment criterion

Use these links to inspect each design choice and reproduce its behavior:

| Criterion | Implementation | Evidence to inspect |
| --- | --- | --- |
| Tool & Interface Design | [Nine typed tools](grantmatch/tools.py) and a [read-only model allowlist](grantmatch/planner.py) | [Schema and validation tests](tests/test_agent.py) check malformed arguments, unauthorized writes and duplicate calls. |
| Context & Memory | [Session state](grantmatch/runtime.py) with an optional SQLite store; a [compacted history summary](grantmatch/context.py) for the model; [long-term decision memory](grantmatch/memory.py) in a vector store, consolidated in the background; ADK context caching configured for hosted models | [Conversation stories](evals/scenarios.json) cover 52 turns. Tests cover [restarts](tests/test_persistence.py), [compaction](tests/test_context.py) and [recall across sessions](tests/test_memory.py). Caching is configured but never triggers at this catalog size. |
| Orchestration & Logic | [Six-role team](grantmatch/team.py), [deterministic scoring](grantmatch/scoring.py) and [validated handoffs](grantmatch/handoff.py) | [Concurrency and veto tests](tests/test_team.py) and [budget boundary checks](tests/test_alternatives.py) cover ordering and correctness. |
| Observability & Tracing | [Structured logs](grantmatch/logs.py) through a logging library, opt-in [OpenTelemetry export](grantmatch/telemetry.py), [PII redaction](grantmatch/privacy.py) with an optional Cloud DLP pass, and [team evaluation reports](evals/team.py) | Tests cover the [log format and trace join](tests/test_logs.py), [span export](tests/test_telemetry.py) and [redaction](tests/test_privacy.py). The Cloud DLP pass is tested with a stand-in transport only. |
| Infrastructure & CI/CD | [Installable package](pyproject.toml), [non-root container](Dockerfile), [GitHub Actions](.github/workflows/ci.yml) and [Terraform](infra/terraform/README.md) for the registry, job identity and smoke job | [Build and test instructions](docs/evaluation.md#continuous-integration-and-container) cover the installed wheel, offline tests and container check. CI validates the Terraform; it has not been applied, and nothing is deployed automatically. |

## Verify the project

Run the local checks in the activated environment:

```bash
python -m pytest
python -m evals.run --replay evals/recorded.json
python -m evals.team --replay
ruff check .
ruff format --check .
```

The [evaluation guide](docs/evaluation.md) distinguishes local regression results from historical live runs. The two suites answer different questions: did the navigator select the right tool, and did the team coordinate safely? A grant fit score, a judge rating and an external assessment score are separate measures.

## Scope and limitations

GrantMatch is a teaching example, not a grant database or funding adviser. It does not retrieve external documents, manage real applications or predict awards. Several parts are deliberately small or unproven:

- **Memory.** Recall matches words, not meaning, and remembers committed decisions only. Without `--store` it lasts for one process.
- **Context caching.** It is configured for hosted models but never triggers, because requests are far below Gemini's minimum cache size.
- **Redaction.** The local detectors are patterns for five kinds of detail. They do not find names or postal addresses.
- **Cloud paths.** The Cloud DLP pass and the Terraform configuration have not been run against Google Cloud by the author. The live model results in the [evaluation guide](docs/evaluation.md) predate the latest changes to what the model receives.

No account, model download, API key or paid service is required to review the offline project. Never put credentials, real applicant data, raw provider logs, session stores or private configuration in the repository or a public demo.

## License

[Apache License 2.0](LICENSE).
