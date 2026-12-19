# {{name}}

A machine learning project started from the [gradflo](https://github.com/nlauchande/gradflo) `{{template}}` template.

```bash
uv run gradflo start
```

This starts JupyterLab and MLflow, wired together, and prints their addresses. Open `walkthrough.ipynb` to begin. The first run downloads the libraries; after that it starts in a few seconds. Press Ctrl-C to stop.

## What is here

| File | What it is |
|---|---|
| `{{script}}` | The script that does the work and logs to MLflow. Start by changing its `{{entry}}` |
| `walkthrough.ipynb` | A notebook that walks through the script step by step |
| `pyproject.toml`, `uv.lock` | The libraries this project uses. gradflo is one of them |
| `.env.example` | Settings you can change. Copy it to `.env` |
| `Dockerfile`, `compose.yaml` | For running the project in containers or on a server |
| `.gradflo/` | The MLflow database, models and logs. Not committed to git |

## Everyday use

| To | Do |
|---|---|
| Start JupyterLab and MLflow | `uv run gradflo start` |
| Add a library | `uv add <name>`, then restart `uv run gradflo start` |
| Check that the script and notebook still run | `uv run gradflo check` |
| Serve a trained model | `uv run gradflo deploy <run-id> --mode realtime` |
| Get the latest gradflo | `uv lock --upgrade-package gradflo` |
| Start again from nothing | Stop gradflo and delete `.gradflo/` |

This folder is its own git repository. Commit your work here and push it wherever you like.

The [gradflo documentation](https://github.com/nlauchande/gradflo#readme) has more, including how to move tracking, training and serving off your laptop.
