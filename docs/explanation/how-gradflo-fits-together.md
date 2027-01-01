# How gradflo fits together

gradflo is small. JupyterLab is where you work, MLflow records what you did, and uv installs everything. gradflo connects the three and gives you something to start from.

## A project that belongs to you

Many starter kits are repositories that you clone and then live inside. Your work mixes with theirs, and updating means merging.

gradflo turns that round. `gradflo new` writes a small project of your own, with its own git history, and the project lists gradflo as a library like any other. So your commits are only your work, and updating gradflo is one line in `uv.lock`. The price is that the template files are copied. A later version of a template does not reach a project you already made.

## What happens when you start

`gradflo start` starts two programs and waits:

1. **MLflow**, with its database and files in `.gradflo/`.
2. **JupyterLab**, with the address of that MLflow in its environment.

That second step is the wiring. MLflow's library looks for an address in `MLFLOW_TRACKING_URI`, and everything JupyterLab starts inherits it: notebooks, and the terminals you open there. That is why a notebook logs to the right place with no configuration, and why a terminal outside JupyterLab does not.

It is also why moving to a shared server is one setting. If the address is already set, gradflo does not start an MLflow and passes yours on.

## Tracking, training and serving

Three jobs are kept apart, so that each can move without the others:

| Job | On your laptop | Somewhere else |
|---|---|---|
| Tracking | The MLflow that gradflo starts | [A shared server](../how-to/share-mlflow.md) |
| Training | A notebook or `train.py` | [The same script on a bigger machine](../how-to/train-elsewhere.md) |
| Serving | `gradflo deploy` | [SageMaker](../how-to/deploy-to-sagemaker.md) |

What connects them is the model in MLflow's standard format. Serving does not need to know which library trained it.

## A script and a notebook

Each template has both, and the notebook calls functions in the script. Notebooks are good for looking, and poor for running again on another machine or reviewing in git. With the logic in `train.py`, you can explore in the notebook and run the same code anywhere.

## Why not containers by default

Containers would give the same result on every machine, but they make notebooks, GPUs and files slower or harder to reach on a laptop. uv's lock file already pins every library. The container files are in your project for when you move to a server, and they install from the same lock file.
