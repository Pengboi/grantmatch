# GrantMatch demo walkthrough

[Quick start](../README.md#run-the-demo-without-credentials) · [Architecture](architecture.md) · [Evaluation](evaluation.md)

This short English walkthrough uses only the offline examples. It shows how a group can explore a budget change without losing its original decision. No account or cloud project needs to appear on screen.

## 1. Introduce the decision

Show the [fictional catalog](../grantmatch/catalog.py). Spark Youth Lab wants $12,000 for a robotics program. A grant that matches every theme has an $8,000 cap. The question is whether Spark can cut the project scope without undermining the program.

## 2. Show why the most relevant grant loses

Run the following from the checkout root after [installation](../README.md#run-the-demo-without-credentials):

```bash
python -m grantmatch 'match spark 12000' 'why G02' 'what if 8000' 'why G02'
```

Point to G01 in first place, then G02's budget exclusion. The preview moves G02 to first place. The second `why G02` still cites $12,000. The preview did not change the active request.

## 3. Show the team review

Run the recorded example:

```bash
python -m evals.team --replay --smoke
```

Identify this as **recorded decisions replayed through the real workflow**, not live cloud inference. Follow the [diagram](../README.md#architecture): three specialists work in parallel, the critic checks the choices, and the report role orders approved evidence. Point out the trade-off: a $4,000 reduction improves thematic fit but may require another funding source.

## 4. Show how you know it works

Run one targeted check:

```bash
python -m pytest tests/test_team_eval.py
```

Open the [test that rejects a changed deadline and an extra claim](../tests/test_team_eval.py). Explain why a plausible answer alone is not enough: the evaluator checks tool calls, state, individual facts and the statements the user sees. The [evaluation guide](evaluation.md#results-on-the-synthetic-examples) separates these checks from the model judge's opinion.

## 5. Show memory and tracing

Run these three commands from the checkout root:

```bash
python -m grantmatch --store grantmatch.db 'match spark 12000' 'save G01'
python -m grantmatch --store grantmatch.db saved
python -m grantmatch --otel console 'why G02'
```

The second command is a new process, and the shortlist still contains G01. The third prints one OpenTelemetry trace: point to the `grantmatch.turn` root span and the ADK agent and tool spans beneath it. Delete `grantmatch.db` afterwards.

## Before sharing a recording

Use a clean terminal view. Hide the shell prompt if it identifies a user or machine. Review every frame for credentials, account details, project IDs, internal addresses, browser tabs and notifications. Use only the fictional data shown here. Do not film a sign-in flow or upload raw logs.
