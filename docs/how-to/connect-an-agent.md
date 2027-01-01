# Connect an agent to a model

This guide gives an AI agent four tools for asking your model: what it does, a prediction, what moved that prediction, and a check of the inputs. It works with any agent that speaks MCP. The tools are a prototype.

To see them work without an agent first, do [the agent tutorial](../tutorials/agent-tools.md).

You need a model trained on a table of numbers, text, or true and false values, by a project whose `train.py` has the templates' `load_data`. The `regression` and `classification` templates fit. `feature-store`, `vision` and `llm` do not.

## 1. Look at what the agent will see

In your project, with the run ID of your model:

```bash
uv run python -m gradflo.tools_server <run-id> --show
```

`gradflo start` does not need to be running. Near the end, under `describe_model`, check that:

- `predicts` describes your data and not the sample data
- `notes` does not say that inputs were checked for type only. If it does, `load_data` no longer gives the data this run was tested on, and you need to train again

## 2. Write down what the data cannot say

Create `model_tool.toml` next to `train.py`. Every line is optional:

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

The names under `[units]` and `[limits]` are your model's input columns. Once a unit is recorded, the agent has to say which unit its value is in, and any other is refused. Write only what you know: a wrong unit here makes every later check confirm the mistake.

## 3. Connect

```bash
uv run python -m gradflo.tools_server <run-id> --config
```

Paste what it prints into your agent's MCP configuration. For Claude Code that is `.mcp.json` in the folder where the agent works. If the file already has servers in it, add this one beside them.

Start a new session with your agent, and approve the new server if it asks. The agent starts and stops the tools itself.

The paths are for your computer, so do not commit them for other people.

## 4. Try a bad value

Ask for a prediction with one value left out, or in the wrong unit. The agent should tell you that the model refused and why. If it makes up the missing value instead, [install the skill](install-skills.md) that teaches it not to.

## After you train again

The configuration points to one run. Change the run ID, or use a name that you can move, such as `models:/progression@live`. [Serve a model](serve-a-model.md#give-a-model-a-lasting-name) shows how to make one.

## Compare predictions with what happened

Have the agent send your own case number as `reference`. Each call is logged in `.gradflo/tool_calls.jsonl`, so you can match them later:

```python
import pandas as pd

calls = pd.read_json(".gradflo/tool_calls.jsonl", lines=True)
outcomes = pd.read_csv("outcomes.csv")  # columns: reference, actual
matched = calls[calls["tool"] == "predict"].merge(outcomes, on="reference")
```

The log holds every input value and is never cleaned up. Treat it like the data it came from.
