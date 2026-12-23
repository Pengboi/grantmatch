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
| `match tide 8000` | Changing applicants clears the shortlist. G06 qualifies on its closing day. |
| `match moss 1000000` | The agent reports no match instead of recommending an ineligible bid. |

Use `help` to list applicants, `reset` to clear the working selection, and `quit` to leave the Python CLI. A command that ends in `?` only reads: `saved?` lists the shortlist, but `match spark 8000?` is declined. See the [English demo walkthrough](docs/demo.md) for a short presentation sequence.

## Keep a session and export traces

Both options are off by default and need no account:

```bash
python -m grantmatch --store grantmatch.db 'match spark 12000' 'save G01'
python -m grantmatch --store grantmatch.db saved
python -m grantmatch --otel console 'match spark 12000'
```

The second command runs in a new process and still lists G01. `--store` keeps the session in a local SQLite file, and `--session NAME` selects a separate one. The file holds what you typed, so keep it private.

The third command prints OpenTelemetry spans to standard error, one JSON object per line. `--otel otlp` sends them to the collector named in `OTEL_EXPORTER_OTLP_ENDPOINT`. See [memory](docs/architecture.md#keep-a-session-between-runs) and [span export](docs/architecture.md#export-opentelemetry-spans).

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
| Tool & Interface Design | [Eight typed tools](grantmatch/tools.py) and a [read-only model allowlist](grantmatch/planner.py) | [Schema and validation tests](tests/test_agent.py) check malformed arguments, unauthorized writes and duplicate calls. |
| Context & Memory | [ADK session state](grantmatch/runtime.py) with pending input, committed budget and shortlist, and an optional SQLite store that resumes a named session | [Eight conversation stories](evals/scenarios.json) exercise 52 turns, including preview isolation, changing applicants and recovery. [Restart tests](tests/test_persistence.py) reopen a stored session. |
| Orchestration & Logic | [Six-role team](grantmatch/team.py), [deterministic scoring](grantmatch/scoring.py) and [validated handoffs](grantmatch/handoff.py) | [Concurrency and veto tests](tests/test_team.py) and [budget boundary checks](tests/test_alternatives.py) cover ordering and correctness. |
| Observability & Tracing | [Structured turn traces](grantmatch/runtime.py), opt-in [OpenTelemetry export](grantmatch/telemetry.py) and [team evaluation reports](evals/team.py) | [Trace example](docs/architecture.md#read-a-trace), [span export tests](tests/test_telemetry.py) and [regression checks](tests/test_team_eval.py) that distinguish live evidence from replay. |
| Infrastructure & CI/CD | [Installable package](pyproject.toml), [non-root container](Dockerfile) and [GitHub Actions](.github/workflows/ci.yml) | [Build and test instructions](docs/evaluation.md#continuous-integration-and-container) cover the installed wheel, offline tests and container smoke check. There is no automatic deployment. |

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

GrantMatch is a teaching example, not a grant database or funding adviser. It does not retrieve external documents, manage real applications or predict awards. Without `--store`, its memory lasts for one process. With it, one session persists in a local file; GrantMatch keeps no profile across sessions, and a model sees only the current question. No account, model download, API key or paid service is required to review the offline project. Never put credentials, real applicant data, raw provider logs, session stores or private configuration in the repository or a public demo.

## License

[Apache License 2.0](LICENSE).
