# Models as agent tools

Train a model in a gradflo project, and one command turns it into tools that any agent speaking MCP can call. The tools do more than predict: they refuse input they cannot read safely, warn when a case is unlike the training data, and say how sure the model can honestly claim to be.

![Sketch: an agent asks for a prediction, Gradflo checks the input, and the answer is a number with a range, a number with a warning, or a refusal](images/model-as-agent-tool.png)

This is a prototype. It is one new module, `gradflo/tools_server.py`, and nothing else in gradflo uses it yet. The official `mcp` package speaks the protocol, so the tools work with clients of the July 2026 version of MCP and with older ones. The checks, the refusals and the log are Gradflo's own.

## Why not just call the predict endpoint

An agent that calls a bare endpoint with a value in the wrong unit, a category the model never saw or two swapped columns gets a confident number back and acts on it. We sent 44 made-up agent calls to both, 32 of them with a mistake planted by hand:

| Planted mistake | Calls | Bare endpoint answers | Tool refuses | Tool answers with a warning | Tool misses it |
|---|---|---|---|---|---|
| Wrong unit | 12 | 12 | 7 | 3 | 2 |
| Swapped columns | 7 | 7 | 1 | 3 | 3 |
| Unseen category | 4 | 4 | 4 | 0 | 0 |
| Impossible value | 5 | 5 | 4 | 1 | 0 |
| Missing column | 4 | 0 | 4 | 0 | 0 |
| **All mistakes** | **32** | **28** | **20** | **7** | **5** |
| No mistake | 12 | 12 | 0 | 0 | 12 answered normally |

Then every held-out row went in as a good call. None of the 363 was refused. 9 were answered with a warning: 4 of 89 on the regression template, 5 of 114 on the classification template, 0 of 160 on the made-up deliveries.

What this does and does not show:

- The five misses are mistakes that leave every value ordinary: `bmi` ten times too small, `bmi` swapped with `bp`, `s3` swapped with `s4`, a delivery's distance swapped with its weight, and a distance in miles that the caller called kilometres. No check on the values alone can see those. The last one is a false statement by the caller.
- Being answered is not the same as being wrong. On the classification template no planted mistake changed the bare endpoint's class, because the model leans on many columns. On the regression template `bmi` in the wrong unit moved the answer from 112 to 245.
- The mistakes were written before the first run and not changed after it, but the same author wrote them and the checks. Real agents will make others.

Run it again with `uv run python tests/tools_server_comparison.py` (about two minutes).

## Connect an agent

Train a model as usual and copy its run ID from MLflow. In your project:

```bash
uv run python -m gradflo.tools_server <run-id> --config
```

This prints the entry to paste into your agent client's MCP configuration:

```json
{
  "mcpServers": {
    "my-project": {
      "command": "/home/me/my-project/.venv/bin/python",
      "args": ["-P", "-m", "gradflo.tools_server", "<run-id>",
               "--project", "/home/me/my-project"]
    }
  }
}
```

The client starts and stops the server itself. `gradflo start` does not need to be running. Starting takes about five seconds. `models:/name/version` and `models:/name@alias` work in place of the run ID.

To see everything the agent will see, without a client:

```bash
uv run python -m gradflo.tools_server <run-id> --show
```

## The four tools

| Tool | What it answers |
|---|---|
| `describe_model` | What the model predicts and does not, every input with its unit and the range or values seen in training, test metrics, how the uncertainty range was made |
| `predict` | The prediction, an uncertainty range or the reason there is none, warnings, the run ID and model version, and a `prediction_id` |
| `explain_prediction` | Which inputs moved this one |
| `check_input` | The same checks as `predict`, without predicting |

`predict` **refuses** a missing or unknown column, a wrong type, a category that was not in the training data (for a column with up to 100 of them), a unit that is wrong, not given or not known to the project, and a number more than a whole range width outside the training data, since that is most likely another unit.

It **answers with a warning and no uncertainty range** when a number is a little outside the training data, when a text value was not in the training data of a column with more than 100 different ones, or when the numbers in the row do not fit together the way they did in every training row.

A refusal looks like this:

```json
{
  "prediction_id": "871ec9ab-5625-481b-a903-8f949bbd107f",
  "status": "refused",
  "problems": ["bmi is 32.1, more than a whole range width outside the training data (-0.0892 to 0.1609). It is probably in another unit or scale, and that cannot be confirmed."],
  "what_to_do": "No prediction was made. Go back to where the values came from. Do not change a number just to make it pass."
}
```

## Where the ranges come from

The server calls `load_data` in your project's `train.py` with the settings the run logged, then scores the test rows and compares the result with the metrics the run logged. Only if they match does it use the data. If the test rows have changed since, it says so, checks types only and gives no uncertainty range. A change to the training rows alone does not show: a category added there later would pass for one the model has seen. The match needs at least one of `rmse`, `mae`, `r2`, `accuracy`, `f1` or `roc_auc` in the run, which both templates log.

The meaning of class numbers comes from `CLASS_NAMES` in `train.py`. Without it, the tools say that the meaning is not recorded.

## Write down what the data cannot say

Units, hard limits and warnings about use are yours to state, in an optional `model_tool.toml` next to `train.py`:

```toml
predicts = "delivery time"
unit = "minutes"
description = "One line about the data and the model."
not_for = "Do not use it for deliveries outside the city."

[units]
distance = "km"

[limits]
distance = [0, 60]
```

Once a unit is recorded, the agent must say which unit its value is in, and any other unit is refused. Nothing is converted. Limits replace the automatic refusal limits for that column.

## The uncertainty range

For a number it is split conformal: the prediction plus or minus the error that 90% of the held-out rows stayed within. For a class it is the set of classes that cannot be ruled out at the same level. We measured the coverage on rows that neither trained the model nor set the range, training again for each of 20 seeds:

| Model | Meant to cover | Covered | Lowest and highest seed | Size |
|---|---|---|---|---|
| Regression template | 90% | 90.3% | 84% to 99% | 209 wide, on a target from 25 to 346 |
| Classification template | 90% | 98.3% | 95% to 100% | 1.07 classes on average |
| Made-up deliveries | 90% | 90.4% | 81% to 96% | 27 minutes wide |

The regression template's range is so wide that it says plainly how little that model knows about one patient. The coverage is an average over cases like the training data, not a promise about any one case. The width is the same for easy and hard cases. The range is withheld whenever there is a warning. Test rows that are also training rows, answer included, are left out of it, since a model's error on a row it was trained on is too small.

## The explanation

One at a time swap with a typical value: each input in turn is replaced by its training median, or the most common value, and the change in the prediction is recorded. It describes the model, not the world. When inputs move together it can mislead, so the answer also gives what all inputs did together and says when the parts do not add up to it.

## Safety

- **Only your own models.** A model file can run code when it is loaded. The server loads a model only from the project's own tracking store (`.gradflo/`, or `MLFLOW_TRACKING_URI` if the project sets it), never from a path or URL, and does not follow a registry entry that points elsewhere. Anyone who can write to that store can still put a model in it.
- **It runs your `train.py`.** Reading the training data imports that file and calls `load_data`. It does not train.
- **Read-only.** No tool trains, deletes, registers or deploys. The local MLflow database is opened in a mode where SQLite refuses writes.
- **Every call is logged** to `.gradflo/tool_calls.jsonl`, refusals too, with the input values. A message that is not a proper MCP call at all is turned away by the `mcp` package and does not reach the log. If the log cannot be written, no answer is given. The file is readable only by you and is not cleaned up, so treat it like the data it holds.

To match outcomes later, have the agent send its own ID as `reference`:

```python
import pandas as pd

calls = pd.read_json(".gradflo/tool_calls.jsonl", lines=True)
outcomes = pd.read_csv("outcomes.csv")  # columns: reference, actual
matched = calls[calls["tool"] == "predict"].merge(outcomes, on="reference")
```

## Judge it in five minutes

From a clone of this repository:

1. `uv run python tests/tools_server_comparison.py`. Read the 44 lines: the bare answer next to the answer without the mistake, and what the tool did.
2. Look at the lines that say `answers` under a planted mistake. Those are the misses.
3. `uv run pytest tests/test_tools_server.py` (about a minute).
4. To try your own agent: `uv run gradflo new ../try-tools -t classification`, train there, and follow "Connect an agent". Ask it to classify a tumour from three measurements and see whether it stops at the refusal or makes up the other 27.

## What is real and what is made up

Real: the trained models, the MLflow store, the bare endpoint (`gradflo deploy --mode realtime`), the MCP client (the `mcp` package's own) and every number on this page. The regression and classification data are scikit-learn's public datasets.

Made up: the 44 agent calls and the delivery data. No language model took part, so how an agent reacts to a refusal has not been tested.

## What does not work yet

- Tables of numbers, text, true or false values and categories only: no images, dates or models with several outputs.
- One model per server.
- `load_data` must return four pandas objects as the templates do. A slow `load_data` makes a slow start.
- XGBoost and LightGBM models should work through their scikit-learn classes but have not been tested. A model of another kind gets the input checks and no range.
- Numbers with only one or two distinct training values count as codes, and any other value is refused.
- The tool list for the 30 column classification template is about 21,000 characters, which an agent reads in every session.

## Suggested later

- A hook in `gradflo/cli.py` that makes this `gradflo tools <run-id>`. At the top of `main`:

  ```python
  argv = sys.argv[1:] if argv is None else argv
  if argv[:1] == ["tools"]:
      from gradflo import tools_server
      return tools_server.main(argv[1:])
  ```

- A line in the README's "Everyday use" table that links here.

Three best next steps:

1. Put a real agent in front of it and count how often it respects a refusal, passes on a warning, or changes a number to get through.
2. Use the log: a report that joins outcomes to predictions and shows whether the 90% range still covers 90%.
3. Have the templates log the ranges and held-out errors at training time, so serving no longer runs `train.py`.
