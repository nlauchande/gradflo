# Agent tools

`gradflo.tools_server` serves one model as four tools over MCP, on standard input and output. It is a prototype. To set it up, see [Connect an agent to a model](../how-to/connect-an-agent.md).

## Command

```text
uv run python -m gradflo.tools_server <model> [options]
```

`<model>` is a run ID, `models:/<name>/<version>` or `models:/<name>@<alias>`. Paths and other addresses are refused. The model has to be in the project's own store: `.gradflo/`, or `MLFLOW_TRACKING_URI` if the project sets it.

| Option | Meaning | Default |
|---|---|---|
| `--show` | Print what the agent will see, and stop | |
| `--config` | Print the entry for an MCP client's configuration, and stop | |
| `--project` | The project's folder | The one you are in |
| `--script` | The script with `load_data` | The project's `train.py` |
| `--log` | Where calls are logged | `.gradflo/tool_calls.jsonl` |

## What a model needs

- A table of numbers, text, or true and false values as input, and one answer per row. Images, dates and several outputs do not work.
- A `load_data(test_size, seed)` in `train.py` that returns `X_train, X_test, y_train, y_test` as pandas objects.
- At least one of `rmse`, `mae`, `r2`, `accuracy`, `f1` or `roc_auc` logged by the run. The server scores the test rows again and compares. If they do not match, it checks types only and gives no uncertainty range.

`CLASS_NAMES` in `train.py`, in class order, gives class numbers their meaning.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `describe_model` | None | What the model predicts and must not be used for, each input with its unit and range, test scores, and how the uncertainty is made |
| `predict` | `inputs`, `units`, `reference` | A prediction, its uncertainty and any warnings, or a refusal |
| `explain_prediction` | `inputs`, `units` | How far each input moved this prediction |
| `check_input` | `inputs`, `units` | The same checks as `predict`, without predicting |

- `inputs` has one value for each input column, by name.
- `units` has the unit of each input that has one in `model_tool.toml`. Required for those, and refused for others.
- `reference` is your own ID for the case, at most 200 characters, kept in the log.

## Status

| `status` | From | Meaning |
|---|---|---|
| `answered` | `predict`, `explain_prediction` | The input looks like the training data |
| `answered_with_warnings` | `predict`, `explain_prediction` | Something is unusual. No uncertainty range is given |
| `refused` | `predict`, `explain_prediction` | The input could not be read safely. `problems` says why |
| `fine`, `would_carry_warnings`, `would_be_refused` | `check_input` | What `predict` would do |
| `failed` | Any | The model or the log broke. No answer is given |

## When a call is refused

- A column is missing or unknown, or has the wrong type.
- A category was not in the training data, for a text column with up to 100 different ones.
- A unit is wrong, not given, or given for a column that has none recorded.
- A number is more than a whole range width outside the training data, or outside `[limits]`.
- A number column had only one or two different values in training, and this is another.

## When a call carries a warning

- A number is a little outside the training data.
- A text value is new, in a column with more than 100 different ones.
- The numbers in the row do not fit together the way they did in training.

## Uncertainty

For a number, `low` and `high`: the prediction plus or minus the error that 90% of the held-out rows stayed within. For a class, `possible_classes`: the ones that cannot be ruled out at the same level. It is an average over cases like the training data, not a promise about one.

## model_tool.toml

An optional file next to `train.py`. Every key is optional, and an unknown one is an error.

| Key | Meaning |
|---|---|
| `predicts` | What the model predicts, in words |
| `unit` | The unit of the prediction |
| `description` | A line about the data and the model |
| `not_for` | What it must not be used for |
| `[units]` | The unit of each input, by column name |
| `[limits]` | `[lowest, highest]` for an input. Replaces the automatic limits for it |

Put a column name with a space in quotes: `"mean radius" = [5, 30]`.

## The log

Each call is one line of JSON in `.gradflo/tool_calls.jsonl`: `time`, `id`, `tool`, `client`, `reference`, `status`, the model (`name`, `run_id`, `model_id`, `model_version`), `inputs`, `units`, `prediction`, `uncertainty`, `warnings` and `problems`. If the call cannot be logged, no answer is given. Only your user can read the file, and nothing cleans it up.
