---
name: gradflo-experiment
description: Run a specific machine learning or prompt experiment in a gradflo project, starting from one of gradflo's templates (regression, classification, vision, llm), and report what the evidence supports. Use when someone asks whether one model, setting, feature or prompt is better than another, wants to try, compare, benchmark, tune or sweep something in gradflo, or asks for an experiment to be designed, run or checked.
---

# Run an experiment with gradflo

An experiment answers one question. The commands are the easy part. Most wrong answers come from a measurement nobody tested, a difference smaller than the noise, or a winner picked from many tries. Five rules hold throughout:

1. **Test the test first.** Show that the measurement notices a setup you broke on purpose.
2. **Find a gap before a fix.** Show where the baseline falls short before you try to improve it.
3. **Start small, with a stop rule** written down before the first run.
4. **Do not trust "done".** Read results back from MLflow. Neither a printed line nor your own summary is a result.
5. **Real data only.** Never report simulated, invented or stand-in output as a result.

## 1. Agree on the question

Write `EXPERIMENT.md` in the project and show it to the user before running anything. If they are not there, make the most cautious choice, write it down as an assumption, and go on only if it costs no money:

```markdown
# <name>
- Question: one sentence that can be answered yes or no
- Baseline: what is used today (if nobody says, the template's defaults, marked as an assumption)
- Variant: the ONE thing that changes
- Metric: which, why it matters, and which direction is better
- Smallest difference worth acting on: a number, from the user
- Data: where it comes from, how many test rows
- Split: random, by time or by group, and why
- Seeds: small 0-2, full 100-109
- Decision rule: wins needed out of how many seeds, and the smallest difference
- Stop rule: most runs, most minutes, most money
- What would make the answer no:
```

The smallest difference worth acting on is the user's to choose. If they do not know, suggest one and mark it as your suggestion. If a run costs money (a hosted model, a cloud GPU), say how many calls it takes and get a yes first.

Commit the file, and `uv.lock` with it, which the first `uv run` creates. If the plan changes later, add a dated line that says why. Do not rewrite it.

### Rows with dates, or several rows for the same thing

Look for this before you write the plan, and ask if the columns do not settle it. The templates split at random. If rows have an order in time, or one customer, patient or machine has several rows, a random split puts the future, or the same customer, in the training rows. The score is then too good for the cases the model will really meet, and the comparison can come out differently. Change the split in `load_data`:

- **Several rows for the same thing:** use scikit-learn's `GroupShuffleSplit` with `random_state=seed`, so nothing is in both parts. The seeds in this skill work as they are.
- **Time:** train on what came before a date and test on the period after it. One fixed date gives the same test rows for every seed, so ten seeds would be one test counted ten times. Let the seed pick the date:

```python
FIRST = 6  # periods to train on before the first test

def load_data(test_size: float = 0.2, seed: int = 0):
    ...  # X, y and `month`, a column of periods that sort in time order
    test_month = sorted(month.unique())[FIRST + seed]
    before, during = month < test_month, month == test_month
    return X[before], X[during], y[before], y[during]
```

Seed 0 now tests the earliest period and each next seed a later one. Change the default seed from 42 to 0 wherever `train.py` has it, sweep with `--seed 0`, and in `experiment.py` set `FULL_SEEDS` to the later periods, such as `range(3, 13)`. With fewer periods, lower the number of seeds, not the share of wins, and say how few there were. Drop the date itself from the inputs unless the model should learn from it.

## 2. Pick the template

| The question is about | Template | What `train.py` or `evaluate.py` can vary |
|---|---|---|
| Predicting a number | `regression` | `model` (`boosting`, `ridge`), `alpha`, `n_estimators`, `max_depth`, `learning_rate` |
| Predicting a class | `classification` | `model` (`boosting`, `logreg`) and the same settings, plus `--sweep` |
| Images | `vision` | `epochs`, `batch_size`, `lr`, `limit`. Installs PyTorch, about 5 GB on Linux |
| A prompt or a language model | `llm` | `--prompt`, `--model`, and the prompts in `PROMPTS` |

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-experiment --template classification
```

In an existing gradflo project, use that. `gradflo new --help` lists the templates this version has. If `agent-experiments` is among them and the question is about a coding agent, use that template and its own guide instead of this skill.

The bundled data is for learning. To answer a question about the user's data, change `load_data` in `train.py` first, then run `uv run gradflo check`. That is only a smoke test: it proves the script runs, not that a result is right.

## 3. Start tracking

It does not return, so run it in the background and send its output to a file:

```bash
mkdir -p .gradflo
uv run gradflo start --no-browser > .gradflo/start.log 2>&1 &
echo $! > .gradflo/start.pid
```

Wait for the line `set MLFLOW_TRACKING_URI=http://127.0.0.1:<port>` in that file. Wait five more seconds and check that `MLflow stopped unexpectedly` has not followed: if another program took the port, the address belongs to that program, and your runs would go there. Then start it again.

**Set that address in every shell you run experiments from.** Without it, runs land in a separate `mlflow.db` and `mlruns/` and never show up in the project's MLflow. When the experiment is finished, stop gradflo with `kill -TERM $(cat .gradflo/start.pid)`. The runs stay.

## 4. Test the test

For `regression` and `classification`, copy `scripts/experiment.py` from this skill's folder next to `train.py`. Fill in the block at the top from `EXPERIMENT.md`, commit it, then:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:<port>
uv run python experiment.py check
```

It checks two things:

- The same seed twice gives the same score.
- A setup you broke on purpose loses. **If it does not lose, stop**: the metric cannot see what you care about, so no later result means anything.

Also check what the metric measures. In the `classification` template class 1 is benign, so `f1` scores finding benign tumours, not malignant ones.

## 5. Find the gap

Look at where the baseline is wrong before you change anything. Load its model from MLflow (`mlflow.sklearn.load_model("runs:/<run-id>/model")`), get the rows from `load_data` with the same seed, and compare:

- its score on the rows it learned from with its score on the test rows. A large gap means it memorises, and a better-set baseline may be the fix.
- its score with always guessing the average or the most common class.
- the rows with the largest errors, or the class it confuses. Do they have something in common?

Use the small seeds for this, never the full ones. If less room is left than the smallest difference, no variant can pass, so stop there. Write down the gap in one line in `EXPERIMENT.md`, with its number.

If the baseline is already as good as the user needs, or all its errors are noise in the labels, say so and stop. That is a finished experiment.

## 6. Run small, then full

```bash
uv run python experiment.py small    # 3 seeds
uv run python experiment.py full     # 10 other seeds, both setups on each
```

After `small`, apply the stop rule. Stopping is reasonable when no seed reached the smallest difference. If the difference moves between seeds by several times your minimum, plan more full seeds now, before you run them. Never report `small` as the answer.

`full` uses seeds that were not looked at before. The result is decided by the rule in the file: enough wins, **and** a mean difference that is worth acting on. Do not change the metric, seeds, minimum or wins needed after seeing results. If you must, it is a new experiment with new seeds.

### Tuning, a sweep, or several variants

A sweep picks its winner on the same test rows it reports, so its best score is too good. **Its gain over the default is never the result, and never the number to quote.** Use it to choose one candidate, after `check` and before `small`:

```bash
uv run python train.py --sweep                      # classification only; 9 settings, seed 42
uv run python -c "import mlflow, sys; print(mlflow.get_run(sys.argv[1]).data.params)" <run-id>
```

The run ID is on the sweep's last line. Read the settings with the second command, not from the rounded scores. Put them in `VARIANT`, commit, and run `small` and `full`.

- Keep the sweep's seed out of the full seeds.
- Say how many candidates were tried. `MAX_MINUTES` and `report` do not count the sweep.
- If the user wants one number, give the mean difference from `full`, with wins out of seeds. When there is no clear difference, say that instead of quoting a gain.
- Each seed splits the same rows again. For a decision that matters, set rows aside in `load_data` before you start and score them once, at the end.

### The vision template

The test images are the same for every seed, and `val_accuracy` is measured on them. `experiment.py` works, with `METRIC = "accuracy"`, but the seeds only show training noise. Runs on a GPU may not repeat exactly, so the same seed can give a slightly different score. Use `limit` for `small`.

### The llm template

`evaluate.py` has no seed, so `experiment.py` does not fit. Run it once per prompt or model:

```bash
uv run python evaluate.py --prompt basic
uv run python evaluate.py --prompt detailed
```

- **Test the test:** add a prompt that should fail, such as one that asks for a colour, and see its accuracy collapse.
- **Compare ticket by ticket.** Each run logs `predictions.json`. Count the tickets only one of them gets right, both ways. A clear difference needs a split at least as lopsided as 6 to 0, 8 to 1, 10 to 2 or 12 to 3 (a sign test at 5%). Anything closer is no clear difference, whatever the accuracies say.
- `tickets.csv` has 24 rows, so one ticket is 4 points of accuracy. Add real labelled examples before you trust a small gap. Do not write the prompt while looking at the rows that will score it.
- A reply that names no single category counts as wrong. Check `unknown_rate`: it is often the format that failed, not the judgement.
- `fake_llm.py` matches keywords. It is for testing the code. **Its scores are never a result.**

## 7. Check it, then report

Before you say anything is done:

```bash
uv run python experiment.py report   # runs finished against planned, and their logged settings
uv run python experiment.py full     # must print the same table, with 0 new runs
```

- Every setup has as many finished runs as planned. Failed runs are reported, not dropped.
- The logged settings are the ones you meant to compare, and differ only in what you meant to change.

Add a result to `EXPERIMENT.md` and give the user the same, in this order:

1. **Answer:** yes, no, or no clear difference. "No clear difference" is a real answer. It does not mean "equally good".
2. **Numbers:** both means, the mean difference next to the smallest worth acting on, and wins out of seeds.
3. **What was run:** how the rows were split and why, seeds, number of runs, how many variants were tried, the data and the MLflow experiment name.
4. **What it does not show:** other data, other sizes, anything you did not test. Comparing two kinds of model at their default settings does not show which is better once tuned.
5. **Next step:** one, or none.

Keep the runs. Do not delete the ones that disagree.
