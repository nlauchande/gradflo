# Compare coding agent setups

The `agent-experiments` template runs a coding agent many times under each setup, scores every run with hidden tests, and says whether the difference is real. Use it to find out whether new instructions help, or whether a small model with a review step does as well as a large one.

Real runs need [Claude Code](https://claude.com/claude-code) installed and signed in, and they cost money. The example needs neither.

## Create the project

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-experiment --template agent-experiments
cd my-experiment
uv run gradflo start
```

Run the commands below in a JupyterLab terminal (**File > New > Terminal**), so that the runs show in MLflow.

## See it run without a model

```bash
python experiment.py
```

A fake agent does three small tasks under three setups, six times each. The report at the end says that its data is simulated. It is also in `results/example/report.md`, and the runs are in the **gradflo-agents-example** experiment in MLflow.

## Describe your own experiment

Everything is in `experiment.toml`, and its comments explain each setting.

1. Give it a new `name`. Once an experiment has runs, only its `repeats` and `cap_usd` can change.
2. Replace the `[agent]` block with the commented one for Claude Code, and choose the model.
3. Add your setups as `[[arms]]`. Each can have its own model, files such as a `CLAUDE.md`, and a gate that sends work back.
4. Add your tasks as `[[tasks]]`. Each needs a folder `tasks/<name>/` with the prompt in `prompt.md` and the hidden tests in `score.py`. Files the agent starts with go in `start/`.

In `score.py`, check only what the prompt asks for. A test for something it leaves open measures how the agent guesses.

## Start small

```bash
python experiment.py run --dry-run
```

This starts nothing. It shows what would run and the most it can cost. Then make three runs and read what they did:

```bash
python experiment.py run --max-runs 3
```

## Run the rest

```bash
python experiment.py run --cap 25
```

The cap is in US dollars, for the whole experiment. No run starts if it could take the total over the cap. Claude Code checks its own limit between responses, so the total can still end up over by about one response.

If it stops halfway, run the same command again. It carries on without repeating runs.

## Read the report

| It says | It means |
|---|---|
| Clear difference | Luck would rarely give a gap this large |
| No clear difference | It could be luck. It does not mean the setups are the same |
| Equally good | The gap is surely smaller than `close_enough` |
| Too few runs to tell | No result could have been clear with this many runs |

The report also says what a passing run costs under each setup. The result is about your tasks only, so add more tasks before you add more repeats.

Commit `results/`, but look at the transcripts first. They hold whatever the agent read.

> **The hidden tests are out of sight, not locked away.** An agent that searches your disk could find them. The report names the runs whose transcript mentions your project's folder.

[Agent experiments in detail](https://github.com/nlauchande/gradflo/blob/main/docs/agent-experiments.md) covers gates, other agents, how runs end, and calling it from another program. To improve one prompt instead of comparing setups, see [Grow an agent's prompt](grow-a-prompt.md).
