# Test and evaluate GrantMatch

[Quick start](../README.md#run-the-demo-without-credentials) · [Architecture](architecture.md) · [Demo walkthrough](demo.md)

Run all commands from the checkout root with the development environment activated. Start offline. A replay checks the application's behavior for previously recorded choices. A live test checks whether a model makes the right choices now.

## What the tests measure

These suites use different inputs and have different pass conditions:

| Suite | Inputs | Pass condition |
| --- | --- | --- |
| [Conversation stories](../evals/scenarios.json) | 8 stories, 52 turns | Correct replies, rankings, exclusions and session changes across turns |
| [Navigator regression](../evals/golden.json) | 16 natural-language questions with local setup steps | One allowed tool, correct normalized arguments, expected facts and visible evidence, unchanged working state |
| [Team regression](../evals/team_cases.json) | 10 different questions: 8 detailed and 2 short | Navigator checks plus the correct role sequence, grounded statements, approval and isolation |
| [Optional independent judge](../evals/judge.py) | Each successful, complete team answer | Advisory ratings only. The judge cannot override a failed functional check. |

The [navigator evaluator](../evals/golden.py) checks that setup steps use local commands and scored questions bypass the command grammar. An invalid model output cannot earn credit merely because the guard converted it to safe help. The [team evaluator](../evals/team.py) allows the three parallel specialists to finish in any order, then requires critique before reporting. It checks the exact deterministic brief and one permitted statement per reviewed role, without prescribing a preferred presentation order.

## Run without a cloud account

Use these commands for the standard development loop:

```bash
python -m pytest
ruff check .
ruff format --check .
python -m evals.run --replay evals/recorded.json
python -m evals.team --replay
```

The [navigator recording](../evals/recorded.json) contains the common tool choices from two independent, blind classification trials. The [team recording](../evals/team_recorded.json) adds specialist selections, critique and ordering decisions. The trials withheld expected answers. These files contain synthetic predictions, not live service traces. Replay uses the ADK runtime, validators, tools and renderer. It does not estimate model accuracy, latency or cost.

A useful negative control is to substitute a wrong grant ID in a test copy and request a forbidden reset in another case. The [regression tests](../tests/test_regression.py) check that both failures are detected, even when the forbidden operation never executes. The [team checks](../tests/test_team_eval.py) also reject a changed deadline, an extra claim and a mismatched provider version.

## Results on the synthetic examples

The following results describe separate runs. They are not an external assessment score:

| Execution | Result | Interpretation |
| --- | --- | --- |
| Python tests | 264 passed | Clean local installation of the current source on Python 3.13 |
| Offline navigator replay | 16/16 | Recorded tool choices exercised against the current code |
| Offline team replay | 10/10 | 50 recorded role decisions; no judge or live model calls |
| Live navigator, Gemini 3.1 Flash-Lite | 14/16 | Used a shortlist read for a submission request and explored grants without a specified budget |
| Live navigator, Gemini 3.5 Flash | 16/16 | Passed both difficult cases on the same set of questions |
| Live team, Gemini 4 Hydrogen with Gemini 3.5 Flash as judge | 1/1 smoke case | Six application roles and one advisory judge. This is **not** a full live team benchmark. |

The two navigator runs used the same dataset. Flash-Lite used 8,144 provider tokens with a reported p95 of 894 ms. Flash used 12,910 tokens with a reported p95 of 2,507 ms. Each run had only 16 observations. The [nearest-rank calculation](../evals/run.py) makes p95 the slowest observation in each run. These measurements do not establish general model superiority or a reliable production latency target.

The live rows are historical. Because of the two Flash-Lite failures, the single navigator now defaults to Gemini 3.5 Flash. The live runs and the blind recordings also predate later changes to what a hosted model receives: a sixth read-only tool (`recall_decisions`), two more instruction lines and the compacted session summary before each question. They also predate the session store, span export, redaction and the rule that a command ending in `?` only reads. **No live run has checked the current prompt.** Rerun the live suites before quoting any live result for the current code.

### A grounding regression we found

The Spark brief showed G04's July 1, 2030 closing date, but an earlier judge input omitted that date. The problem affected three of the eight detailed examples. The evaluator now supplies [structured catalog facts](../evals/team.py) for every listed grant, independently of the statements that the agents selected. A single-grant explanation sends facts for only that grant. No expected answers go to the judge.

On the Spark smoke case, the first judge gave grounding 1/2. A later recheck gave **2/2 each for grounding, actionability and clarity**. That recheck used 7,390 application tokens and 2,638 judge tokens. The judge provides numerical ratings, not reasons. One repeat cannot establish why a rating changed. The regression test checks the presence of the source facts rather than demanding a particular subjective rating.

## Live Vertex AI

**Live calls are optional and may incur charges.** Use only invented requests. Before running them, confirm the following prerequisites:

- An authorized project with Vertex AI access, quota and a supported Gemini model in your chosen location.
- Local authorized-user **Application Default Credentials (ADC)** for that project. Use your approved sign-in process. A normal CLI login alone does not establish ADC.
- An environment without API keys, credential-file overrides or custom endpoint overrides. The [Vertex adapter](../grantmatch/vertex.py) rejects those settings. User ADC can store a reusable refresh token on disk. Never copy it into the project.

Replace `YOUR_PROJECT_ID` with the project you intend to charge. The application explicitly selects the resource and quota project for this process. It does not grant permissions, enable APIs, deploy an agent or change your persistent CLI defaults.

### Start with one question

Choose the path you want to test. Each line below is a separate, potentially billable run:

```bash
# One navigator request.
python -m evals.run --vertex-project YOUR_PROJECT_ID --smoke

# Up to six role calls. Add --judge for at most one more.
python -m evals.team --vertex-project YOUR_PROJECT_ID --smoke --judge

# Ask your own synthetic question and inspect the live role trace.
python -m grantmatch --team --vertex-project YOUR_PROJECT_ID --trace 'Which grants suit Spark Youth Lab at $12,000 if we could reduce scope?'
```

The single navigator defaults to `gemini-3.5-flash`. The lighter `gemini-3.1-flash-lite` failed two of the 16 navigator cases; pass `--model` to compare it. The [team defaults](../grantmatch/models.toml) use `gemini-4-hydrogen` for the six application roles and `gemini-3.5-flash` for the optional judge. Both use the `global` location unless overridden. The six roles share one authorized client. Live evaluation requires a matching model ID or a three-digit version suffix and positive provider token usage. A model or transport error never silently triggers a replay.

`--team` is explicit. Without it, `python -m grantmatch --vertex-project YOUR_PROJECT_ID` runs only the navigator. The local `--demo` flag cannot be combined with live inference. A recognized command such as `why G02` also bypasses the model; use a free-form question to test live interpretation.

### Check the Cloud DLP pass

The optional second redaction pass needs the Cloud DLP API enabled in the project and permission to use it, in addition to the user ADC described above. This command makes one paid inspection request and no model call:

```bash
python -m grantmatch --dlp-project YOUR_PROJECT_ID 'Reach me at jo@example.org about G02'
```

A working setup prints `Removed before processing: EMAIL_ADDRESS ×1.` and then the usual reply to an unrecognized request. The local detectors find this address on their own, so the count alone does not prove the remote call succeeded: a failed call ends the turn with `Turn failed (RedactionError)` instead. This path is covered by [tests with a stand-in transport](../tests/test_privacy.py). The author has **not** run it against the live service.

### Compare configurations

Use `--model` to override the navigator or all six team roles for one run. It never overrides the judge. Use `--location` to select a different supported location. For a team experiment, save a TOML file named `candidate.toml` at the checkout root, for example:

```toml
default = "gemini-4-hydrogen"
discovery = "gemini-3.1-flash-lite"
judge = "gemini-3.5-flash"
```

The [configuration loader](../grantmatch/roles.py) rejects unknown keys and malformed model IDs. With `--judge`, choose a different model from every application role. A full navigator run makes up to 16 paid generations. A full team run expects 50 role calls and permits at most 60. Judging adds at most one call per successful detailed case, with a maximum of 70 total calls if routing changes.

Create a baseline and compare only the same suite, execution mode and case selection. These examples are independent of the one-question checks:

```bash
python -m evals.run --vertex-project YOUR_PROJECT_ID --report reports/navigator-base.json
python -m evals.run --vertex-project YOUR_PROJECT_ID --model gemini-3.1-flash-lite --baseline reports/navigator-base.json --report reports/navigator-candidate.json

python -m evals.team --vertex-project YOUR_PROJECT_ID --report reports/team-base.json
python -m evals.team --vertex-project YOUR_PROJECT_ID --config candidate.toml --baseline reports/team-base.json --report reports/team-candidate.json
```

Team runs must also agree on whether judging was enabled. `New failures: none` means no previously passing case failed. Check the total pass count too: an existing failure can persist. Use a fresh output path on each run. Git ignores `reports/`, `candidate.toml` and `*.local.toml` files.

## Debug a failure

Read the exit code and the affected case ID first:

| Exit | Meaning | Next check |
| --- | --- | --- |
| `0` | Every selected case passed | Check the mode, sample size and optional judge ratings before interpreting results. |
| `1` | At least one behavioral check failed | Compare expected and actual tools, arguments, state changes, evidence and role order. |
| `2` | The run could not complete or verify the provider | Check the report path, baseline compatibility, user ADC, model access, location and quota. |

Team reports include per-role timing and usage, requested and returned model names, rejected handoffs and optional judge scores. Navigator reports include case outcomes, provider tokens and p95. Use the [trace guide](architecture.md#read-a-trace) for individual turns. Keep reports and debug logs private.

To add a regression, write an invented prompt and independently check the expected answer against the catalog. Include local setup turns and stable evidence fragments. Capture the tool predictions separately. Never regenerate expected labels from model predictions. A dataset change requires a new baseline.

## Continuous integration and container

On pushes and pull requests, the [GitHub Actions workflow](../.github/workflows/ci.yml) installs the package, checks the installed model settings outside the source tree, lints the code, runs the tests, and replays both suites. The workflow then builds the [container](../Dockerfile) and verifies that the isolated demo ends with G02 on the shortlist. A second job runs `terraform init -backend=false` and `terraform validate` on the [infrastructure configuration](../infra/terraform/README.md); it checks the configuration against the provider schema and applies nothing. The workflow has read-only repository permissions, requires no cloud secrets and does not publish or deploy anything.

With Docker available, run these checks from the checkout root:

```bash
docker build -t grantmatch:local .
docker run --rm --network none --read-only --tmpfs /tmp grantmatch:local
docker run --rm -it --network none --read-only --tmpfs /tmp grantmatch:local --trace
```

The build needs package and image downloads. The runtime uses a non-root user, and the commands above disable networking. The image contains the installed application, not the evaluation checkout. The badge in the [README](../README.md) shows the latest hosted run of the workflow. Nothing is deployed.
