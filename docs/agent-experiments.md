# Agent experiments

The `agent-experiments` template runs a coding agent many times under a few setups and compares them. It is for questions such as:

- Do these instructions in `CLAUDE.md` help, and what do they cost?
- Does a small model with guidance and a review step do as well as a large one, for the same money?
- Did the new version of our skills make anything worse?

One run cannot answer these. The same agent on the same task gives a different result each time, so the template repeats every combination and sets each difference against the spread between identical runs.

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-experiment --template agent-experiments
cd my-experiment
uv run gradflo start
```

The example runs with a fake agent, so you can see all of it without a model.

## The words

| Word | Meaning |
|---|---|
| **Harness** | The tool that runs a model as a coding agent. Claude Code is the one supported today |
| **Arm** | A setup to compare: a harness, a model, files laid into the workspace, and optionally a gate |
| **Task** | A prompt, the files the agent starts with, and hidden tests |
| **Run** | One arm on one task, once. It gets a workspace of its own and ends with a score |
| **Attempt** | One call to the agent. A run has more than one if the arm has a gate that sends work back |
| **Gate** | A program of yours that looks at each attempt and accepts it or says what to fix |

## Setting it up

Everything is in `experiment.toml`; the comments in it cover each setting.

**A task** is a folder in `tasks/` with:

- `prompt.md`: what the agent is asked.
- `start/`: the files it starts with, if any. `repo` and `ref` can take them from a git commit in its place.
- `score.py`: the hidden tests. It gets the workspace as its argument and prints `{"score": 0 to 1, "checks": {"name": true}}` on its last line. Check only what the prompt asks for. A test for something it leaves open measures how the agent guesses, not how well it works.

**An arm** takes its defaults from `[agent]` and can set its own:

- `harness`, `version`, `model`, `args` and `max_usd_per_run`. An arm with another harness than `[agent]` does not take its version, model and arguments from there. The limit covers all the attempts of a run, so giving two arms the same limit gives them the same money.
- `files`, a folder laid over the task's files, or `repo` and `ref` for a commit, tag or branch. `remove` takes files out first, and `paths` picks only some.
- `gate` and `max_attempts`. The gate prints `{"pass": true, "feedback": "", "cost_usd": 0}`. If it says no, the agent is called again in the same workspace, in a new conversation, with the task and the feedback.

The whole definition is fixed when the first run starts. If a prompt, a hidden test, a model or a limit changes after that, the template refuses to add runs that could not be compared with the old ones.

## Real runs with Claude Code

Install Claude Code, sign in, and use the second `[agent]` block in `experiment.toml`. Then start small:

```bash
python experiment.py run --dry-run       # checks the setup and the hidden tests, starts nothing
python experiment.py run --max-runs 3    # a pilot
python experiment.py run --cap 25        # the rest
```

- **One version, one model.** Give `version` what `claude --version` says, and `model` its full name. See [below](#one-version-and-one-model).
- **What the agent loads.** The guidance in the workspace, and not your own settings, skills and MCP servers. The workspace is a temporary folder outside the project.
- **Permissions.** With `acceptEdits` the agent can edit files, and other commands that need a yes are refused; the report lists runs where that happened. `bypassPermissions` lets it run anything, so use that only in a container or a machine you can throw away.
- **The hidden tests are out of sight, not locked away.** An agent that searches your disk could find them. The report names runs whose transcript mentions the project's folder. For a stronger guarantee, run the experiment where the agent has a user of its own.
- **Costs** are the ones Claude Code reports, at list prices. It checks its limit between model responses, so a run can go over `max_usd_per_run` by one response, and the last run can go over the cap by that much. A run that dies without reporting counts as the most it was allowed. On Windows that can include runs that hit the time limit, because Claude Code may not get to report there.

## One version and one model

Two runs compare only if the same version of the harness ran the same model. A new Claude Code can change the prompts, the tools and how cost is counted, and it can change what a short model name means: `--model sonnet` starts `claude-sonnet-5-5` in Claude Code 2.1.353 and `claude-sonnet-5-6` in 2.1.354. So the template holds every run to one of each:

- **The version is fixed at the first run.** `plan.json` keeps the version of each arm's harness, and every later start checks the machine against it. After an update it refuses to add runs, and says how to get the old version back. To choose the version yourself, or to make two experiments use the same one, set `version` in `[agent]` or in an arm: nothing starts on another version.
- **A model needs its full name.** `sonnet`, `opus` and `haiku` are refused for Claude Code.
- **Every run is checked again when it ends.** The transcript says which version made the run and which model answered. If either is not the one the arm is held to, for example because Claude Code updated itself in between or fell back to another model, the run ends as `mismatched`: it is kept, with its cost, but not compared, and the experiment stops. A subagent that the harness gives a smaller model is not a mismatch.
- **What is recorded.** Each run has `agent_version`, `model` (every model that was used, subagents included) and `main_model` (the ones that took the agent's own turns), in `runs.jsonl`, `runs.csv` and as MLflow parameters next to `model_asked`. The report says what every arm was held to.

Claude Code does not update itself during a run, because the template turns that off. It can still update between runs, when you use it yourself; that is what the checks catch. To install a version: `npm install -g @anthropic-ai/claude-code@2.1.358`.

Not fixed: the model behind a full name, if its provider changes it without changing the name, and the small model Claude Code uses for jobs of its own.

## Other harnesses

| `harness` | What it is |
|---|---|
| `claude-code` | Claude Code. The supported way to run a real agent |
| `fake` | A stand-in for the example and the tests. It knows only the three example tasks |
| `command` | Any `command` of yours that works in the current folder and reads the prompt from standard input |

With `command` you get scores, times and patches, but the template cannot hold it to `max_usd_per_run`, keep your own settings out of it, or tell a missing sign-in from a failure. Cost, tokens and the trace are there only as far as it prints them the way Claude Code does. Its cost is known if it ends with a line such as `{"type": "result", "total_cost_usd": 0.12}`; otherwise the most allowed is counted as spent.

To support another harness properly, add a class to `harnesses.py`. It says how to start the harness and turns what it prints into the state, cost, tokens and steps that everything else works with. Before you compare it with Claude Code, check three things:

- **Money.** Some harnesses report tokens and no cost, or have no spending limit of their own. The cap then counts the most allowed for every run, and nothing stops a run at that amount but the time limit.
- **Guidance.** Claude Code reads `CLAUDE.md` and `.claude/`; many others read `AGENTS.md`. Put the same guidance in the arm under the name its harness reads, or you compare guidance with none.
- **Isolation.** Make sure it does not also load your own guidance and skills from your home folder.

## How runs end

| State | Counts | Meaning |
|---|---|---|
| `completed` | yes | The agent finished, and the gate accepted the work if there is one |
| `rejected` | yes | The gate still said no when the attempts, the money or the time ran out |
| `failed`, `timed_out`, `over_budget` | yes | Scored on what it left behind |
| `unavailable` | no | No model could be reached: not signed in, a usage limit, an outage. Made again |
| `mismatched` | no | Another version of the harness, or another model, did the work. The experiment stops. Made again once that is put right |
| `interrupted` | no | The experiment itself was stopped. Made again |

All of them are recorded, with what they cost.

## Reading the report

- **Clear difference**: if the arms were the same, a gap this large would come up less than 5% of the time, for all the pairs of arms together. This is a permutation test within each task, so it does not depend on the shape of the scores.
- **No clear difference**: it could be luck. It does not mean the arms are the same. The report says how large a difference this many runs would usually find.
- **Equally good**: the gap is surely smaller than `close_enough`. This is what to aim for when you want to show that a cheap setup matches an expensive one. It takes many more runs than finding a difference: with three arms whose scores vary as much as in the example, about 40 repeats of 3 tasks for a gap of 0.1.
- **Too few runs to tell**: no result could have been clear with this many runs.

*What a passing run costs* divides everything an arm spent, failures included, by the runs that passed. Beside it is how often the agent's own tests passed while the hidden ones did not.

The results are about the tasks in the experiment. To say something about a kind of work, add more tasks before you add more repeats.

## Files, and moving to another machine

Everything is written to `results/<name>/` first, and copied to MLflow from there:

```
results/<name>/
├── plan.json      what is compared: commits, hashes of prompts and hidden tests, limits, harness versions
├── runs.jsonl     a line when a run starts and one when it ends; only ever added to
├── runs/          for each run: transcripts, the patch it made, scores, gate answers
├── runs.csv, report.md, report.json, scores.png
```

Commit that folder. On another machine, `python experiment.py run` carries on from it, and `python experiment.py report` fills an empty MLflow server with every run and trace. Transcripts hold whatever the agent read, so look before you publish them.

## Calling it from another program

```bash
python experiment.py run experiment.toml --cap 25 --max-runs 3 --json
```

prints one line of JSON on standard output, and progress on standard error. From Python, with the project's folder on the path:

```python
from experiment import run, report

status = run("experiment.toml", cap_usd=25, max_runs=3)
status["state"]       # complete, capped, paused, interrupted, unavailable, mismatched or scoring_failed
status["spent_usd"]
status["comparisons"], status["cost_per_pass"], status["warnings"]
```

Call it again to continue. With `dry_run=True` (or `--dry-run`) the answer has `most_usd`, the most the remaining runs can cost, and `definition`, with a hash of every prompt and hidden test, so a person can approve exactly those before any money is spent. The command ends with 0 when it stopped as planned, 1 when something needs attention (`unavailable`, `scoring_failed`, `interrupted`) and 2 for a mistake in the settings.

## In MLflow

Each experiment has its own MLflow experiment, `gradflo-agents-<name>`, with one parent run for the report and one child run for each run.

Which of MLflow's GenAI features the template uses, checked in December 2026 with MLflow 3.18 and 3.19. Those that need a model or a gateway were judged from their documentation; the others were tried.

| Feature | Verdict | Why |
|---|---|---|
| Traces | **use now** | Built from the transcript after each run, so nothing is added to the workspace, and runs that were killed have one too |
| Feedback on traces | **use now** | Carries the hidden score and the agent's own test result, with the checks that failed |
| Token use and cost on traces | **use now** | Fills in the cost and token columns and charts |
| `mlflow.genai.evaluate` with a code scorer | optional | `report --evaluation-runs` makes one evaluation run per arm, to compare arms side by side in the UI |
| `mlflow.genai.compare_evaluations` | left out | Drops repeats of a task unless the repeat number is an input. Then it pairs repeats by number, which is arbitrary: in simulations another order changed the verdict in 1 of 3 experiments that had a real difference. No correction for several arms. Works on the evaluation runs if you want it |
| `mlflow autolog claude` | left out | Writes settings into the workspace, which changes what is tested, and recorded nothing with `claude -p` in our test |
| Claude Code's OpenTelemetry export to MLflow | left out | Works with `claude -p` from environment variables alone, but a killed run has no trace, and an MLflow server must be up during the runs |
| Review queues | optional | Good for a person to read transcripts of odd runs; add traces to a queue in the UI |
| LLM judges, `ToolCallCorrectness`, `ToolCallEfficiency` | optional | Need a second model and add its cost and noise. Hidden tests are the score; use a judge for what tests cannot see |
| Judge alignment | left out | Only matters once there is a judge |
| Issue detection (`detect_issues`, 3.19) | optional | Groups failures over many traces. Needs a model, and a server with background jobs on |
| Evaluation datasets | left out | Tasks here are folders with files and hidden tests, pinned by hash in git; a dataset holds rows |
| `@mlflow.test` | left out | One pass or fail for CI, with no repeats |
| Prompt registry and prompt optimization | left out | Prompts are files, pinned by hash. Optimizing on the tasks you measure with would spoil them |
| Skill registry | left out | Experimental. An arm can already take skills from a git commit |
| Agent versions (`LoggedModel`, git versioning) | left out | The arm's commit, gate and model are parameters on every run |
| AI Gateway budgets | left out | Limit spending per day or week for a whole server, not per run or experiment |
| `test_agent`, conversation simulation | left out | For chat agents with several turns |
