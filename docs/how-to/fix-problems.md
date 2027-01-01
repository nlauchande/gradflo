# Fix common problems

## My run is not in MLflow

You probably trained from an ordinary terminal. Only notebooks and JupyterLab's own terminals know where gradflo's MLflow is. Elsewhere, MLflow makes a separate store: a file called `mlflow.db` and a folder called `mlruns` in your project.

Use a JupyterLab terminal (**File > New > Terminal**), or give the address that gradflo printed when it started:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 uv run python train.py
```

Delete the stray `mlflow.db` and `mlruns` once you have nothing in them you want. Git ignores both in a new project. In one made with an older gradflo, add `mlflow.db` and `mlruns/` to `.gitignore`.

## gradflo started on another port

The usual port was busy, often because another gradflo is running. gradflo takes the next free one and prints it. Use the printed address. For commands that look for MLflow on port 5001, such as `gradflo deploy`, add `--tracking-uri` with that address, or set `MLFLOW_PORT` in `.env`.

## `Port 5050 is already in use` when I serve a model

Something else answers on that port, most often a model you are already serving. Stop that one with Ctrl-C, or give the new one the port that the message suggests, such as `--port 5051`.

If you see `address already in use` after `Serving`, your gradflo is older. The **old** model is then still the one answering. [Update gradflo](change-your-project.md#update-gradflo), or stop the old model first.

## `MLflow is not installed in this environment`

You ran `gradflo` outside a project. Go into your project's folder and use `uv run gradflo`.

## MLflow or JupyterLab stopped while starting

gradflo prints the last lines of its log. The whole logs are `mlflow.log` and `jupyter.log` in `.gradflo/logs/`.

## `API request to http://127.0.0.1:5001 ... failed`, with `Read timed out` or `Connection reset`

Older versions of gradflo ran MLflow as two processes, and now and then a request got no answer, mostly on Windows. gradflo now runs it as one. [Update gradflo](change-your-project.md#update-gradflo), then run the script or cell again.

## JupyterLab asks for a token or password

Use the whole address gradflo printed, with `?token=` and what follows. The token is also in `.gradflo/jupyter_token`, and stays the same between starts.

## `Could not reach a model`

The `llm` template found no language model. Start Ollama and run `ollama pull llama3.2`, or set up a hosted one as in [Compare prompts](compare-prompts.md#choose-a-model).

## A feature `is not approved`, or `has changed since it was approved`

Run `uv run gradflo features approve` in a terminal. It needs a person. An agent or a script gets `A person has to approve features, in a terminal.`

## `Window RANGE expressions cannot be NULL`

Older versions of gradflo refused a window such as `RANGE BETWEEN INTERVAL 90 DAY PRECEDING`. [Update gradflo](change-your-project.md#update-gradflo) and draft again.

## The agent tools say `No tracking store`

The model was not trained into this project's MLflow. See [My run is not in MLflow](#my-run-is-not-in-mlflow), then train again.

## Something else

Check that the project itself still works:

```bash
uv run gradflo check
```

If it does not, and you have not changed the code, [report it](https://github.com/nlauchande/gradflo/issues) with what it printed. Remove any tokens first.
