# Fix common problems

## My run is not in MLflow

You probably trained from an ordinary terminal. Only notebooks and JupyterLab's own terminals know where gradflo's MLflow is. Elsewhere, MLflow makes a separate store: a file called `mlflow.db` and a folder called `mlruns` in your project.

Use a JupyterLab terminal (**File > New > Terminal**), or give the address that gradflo printed when it started:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 uv run python train.py
```

Delete the stray `mlflow.db` and `mlruns` once you have nothing in them you want. They are not in `.gitignore`, so do not commit them.

## gradflo started on another port

The usual port was busy, often because another gradflo is running. gradflo takes the next free one and prints it. Use the printed address. For commands that look for MLflow on port 5001, such as `gradflo deploy`, add `--tracking-uri` with that address, or set `MLFLOW_PORT` in `.env`.

## `address already in use` when I serve a model

Port 5050 is taken, most often by a model you are already serving. Stop that one with Ctrl-C, or give the new one another port with `--port 5060`.

Watch for this: gradflo can print `Serving` with the new model's run ID just before the error, while the **old** model is still the one answering on that port.

## `MLflow is not installed in this environment`

You ran `gradflo` outside a project. Go into your project's folder and use `uv run gradflo`.

## MLflow or JupyterLab stopped while starting

gradflo prints the last lines of its log. The whole logs are `mlflow.log` and `jupyter.log` in `.gradflo/logs/`.

## JupyterLab asks for a token or password

Use the whole address gradflo printed, with `?token=` and what follows. The token is also in `.gradflo/jupyter_token`, and stays the same between starts.

## `Could not reach a model`

The `llm` template found no language model. Start Ollama and run `ollama pull llama3.2`, or set up a hosted one as in [Compare prompts](compare-prompts.md#choose-a-model).

## A feature `is not approved`, or `has changed since it was approved`

Run `uv run gradflo features approve` in a terminal. It needs a person. An agent or a script gets `A person has to approve features, in a terminal.`

## `Window RANGE expressions cannot be NULL`

DuckDB accepts a window such as `RANGE BETWEEN INTERVAL 90 DAY PRECEDING`, but gradflo's check of which files a query reads does not. Join the table to itself instead, as in [Build a feature list](build-a-feature-list.md#4-calculate-features-with-sql).

## The agent tools say `No tracking store`

The model was not trained into this project's MLflow. See [My run is not in MLflow](#my-run-is-not-in-mlflow), then train again.

## Something else

Check that the project itself still works:

```bash
uv run gradflo check
```

If it does not, and you have not changed the code, [report it](https://github.com/nlauchande/gradflo/issues) with what it printed. Remove any tokens first.
