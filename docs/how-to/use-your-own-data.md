# Use your own data

This guide replaces the sample data in a project made from the `regression` or `classification` template. For the others, see [Other templates](#other-templates) at the end.

## 1. Put the file in `data/`

Make a `data` folder in your project and put your file there. The project's `.gitignore` leaves `data/` out of git, so private data is not committed by accident. It also means that nobody gets the data by cloning your project.

## 2. Change `load_data`

Open `train.py`. Replace the body of `load_data`, and nothing else, so that it returns the same four pieces: training inputs, test inputs, training answers and test answers.

For a CSV file with a `price` column to predict and a `city` column of text:

```python
import pandas as pd


def load_data(test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test."""
    table = pd.read_csv("data/houses.csv")
    X = table.drop(columns=["price"])
    X = pd.get_dummies(X, columns=["city"], dtype=float)  # text becomes columns of 0 and 1
    return train_test_split(X, table["price"], test_size=test_size, random_state=seed)
```

The templates' models take numbers only, which is why text has to become numbers here.

For `classification`, the answer column holds 0 and 1. Keep `stratify=` in the call to `train_test_split`, and change `CLASS_NAMES` to the names of your two classes, 0 first. The template's scores are for two classes. With more, change the metrics in `train` too.

> **Do your rows have dates, or several rows for the same person?** Then do not split at random, because the model would be tested on things it has already seen. Train on the earlier rows and test on the later ones, or keep each person's rows on one side. [Features and time](../explanation/features-and-time.md) says why.

## 3. Change the names

- `EXPERIMENT`, near the top of `train.py`, is the name your runs are grouped under in MLflow.
- The text at the top of `train.py` describes the data. [Agent tools](../reference/agent-tools.md) read its `Data:` paragraph out to agents, so make it true.

## 4. Check it

```bash
uv run gradflo check
```

This runs `train.py` and the notebook against a temporary MLflow server, so your real runs are left alone. It ends with `All good`, or shows the error.

The notebook's text still talks about the sample data. Edit it as you go.

## Other templates

| Template | Change |
|---|---|
| `feature-store` | `load_data` in `train.py` and the list in `features/features.toml`. See [Build a feature list](build-a-feature-list.md) |
| `vision` | `load_data`, `CLASS_NAMES` and the first layer of `SmallCNN` in `train.py` |
| `llm` | `tickets.csv`, and `LABELS` and `PROMPTS` in `evaluate.py`. See [Compare prompts](compare-prompts.md) |
| `nursery` | `desk.py`, `cases/` and `prompts/v0.md`. See [Grow an agent's prompt](grow-a-prompt.md) |
| `agent-experiments` | `experiment.toml`, `tasks/` and `arms/`. See [Compare coding agent setups](compare-coding-agents.md) |
