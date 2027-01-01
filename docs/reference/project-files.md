# Project files

What `gradflo new` creates, and what appears later.

| File or folder | What it is | In git |
|---|---|---|
| `train.py` | The script that trains and logs to MLflow. `evaluate.py` in the `llm` template, `nursery.py` in `nursery`, `experiment.py` in `agent-experiments` | Yes |
| `walkthrough.ipynb` | A notebook that goes through the script step by step | Yes |
| `pyproject.toml` | Your libraries. gradflo is one of them | Yes |
| `uv.lock` | The exact version of every library. Appears the first time you use `uv run` | Yes, commit it |
| `.python-version` | The Python version uv uses: 3.13 | Yes |
| `README.md` | A short guide to the project | Yes |
| `.env.example` | The [settings](settings.md) you can change | Yes |
| `.env` | Your settings, if you make one | No |
| `Dockerfile`, `compose.yaml`, `.dockerignore` | For [containers](../how-to/run-in-containers.md) | Yes |
| `data/` | Your data, and what templates download | No |
| `results/` | The runs and reports of the `agent-experiments` template | Yes, except its `.lock` files |
| `.venv/` | The installed libraries. uv makes it again if you delete it | No |
| `.gradflo/` | Runs, models and logs. See below | No |
| `mlflow.db`, `mlruns/` | Only there if you [trained outside JupyterLab](../how-to/fix-problems.md#my-run-is-not-in-mlflow) | No |

Some templates add files of their own. See [Templates](templates.md).

## Inside `.gradflo/`

| File or folder | What it is |
|---|---|
| `mlflow.db` | The MLflow database: runs, settings and scores |
| `artifacts/` | Models, plots and other files that runs logged |
| `logs/mlflow.log`, `logs/jupyter.log` | What the two servers printed |
| `jupyter_token` | The token in JupyterLab's address |
| `tool_calls.jsonl` | Every call to the [agent tools](agent-tools.md), input values included |
| `feast/` | A Feast project, if you [join with Feast](../how-to/join-with-feast.md) |
| `nursery/replies.jsonl` | Model replies kept by the `nursery` template |

Deleting `.gradflo/` deletes all your runs and models. Your code and data stay.

## Libraries

Every project has DuckDB, ipywidgets, JupyterLab, Matplotlib, MLflow, NumPy, pandas, scikit-learn, seaborn and the `mcp` package. The `vision` template adds PyTorch and torchvision, and `llm` adds `openai`. The extra `gradflo[server]` adds `boto3` and a Postgres driver.
