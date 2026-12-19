# gradflo

A local machine learning environment that starts with one command: JupyterLab, MLflow experiment tracking and the usual libraries, already wired together, plus four starter templates.

Website: <https://nlauchande.github.io/gradflo/>

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and nothing else. uv installs Python and every library for you.

```bash
uvx gradflo new my-project
cd my-project
uv run gradflo start
```

The first command asks which template you want and creates `my-project/`, a folder of your own with its own git repository. You do not clone gradflo or work inside it: your project depends on gradflo the way it depends on any other library.

The first run downloads a little under 1 GB of libraries. After that `uv run gradflo start` takes a few seconds and prints two addresses:

- **JupyterLab**, where you work. Open `walkthrough.ipynb` to begin.
- **MLflow**, where every training run is recorded: parameters, metrics, plots and the trained model.

Notebooks log to MLflow with no configuration. Press Ctrl-C in the terminal to stop both.

## Your project

```
my-project/
├── train.py             the script that trains and logs to MLflow
├── walkthrough.ipynb    a notebook that walks through it
├── pyproject.toml       your libraries; gradflo is one of them
├── .env.example         settings you can change
├── Dockerfile, compose.yaml   for containers and servers
└── .git/                your own history, with a first commit
```

It is an ordinary git repository with no link to gradflo's. Commit your work, add a remote and push it wherever you like:

```bash
git remote add origin https://github.com/<you>/my-project
git push -u origin main
```

Commit `uv.lock` too (it appears on the first run). It pins every library, so a teammate or a server gets the same versions as you.

Your project accepts fixes to the gradflo release it started with (`gradflo>=0.1,<0.2`), and it only moves when you ask:

```bash
uv lock --upgrade-package gradflo
```

To move to a newer release series, change the range in `pyproject.toml` first. The [releases page](https://github.com/nlauchande/gradflo/releases) says what changed.

## Templates

Each template is a script that trains and logs to MLflow, and a notebook that walks through it: look at the data, train, compare runs, load the model back and predict. Choose one when you create a project, either when asked or with `--template`:

```bash
uvx gradflo new my-project --template classification
```

| Template | Problem | Data | Extra libraries |
|---|---|---|---|
| [`regression`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/regression) | Predict a number | Diabetes progression (bundled) | none |
| [`classification`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/classification) | Predict a class, with a hyperparameter sweep | Breast cancer diagnosis (bundled) | none |
| [`vision`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/vision) | Classify images with a small CNN | FashionMNIST (30 MB download) | PyTorch, installed for you |
| [`llm`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/llm) | Prompt a language model, trace and score it | Support tickets (in the project) | `openai`, installed for you |

To make the project yours, change the `load_data` function in `train.py`.

The scripts also run on their own. In a JupyterLab terminal:

```bash
python train.py --sweep
```

### The vision template

PyTorch is large: about 5 GB on Linux, where it includes NVIDIA GPU support. Training uses an NVIDIA or Apple GPU when there is one, otherwise the CPU (about 20 seconds per pass over the data on a 4-core machine).

### The LLM template

It talks to any OpenAI-compatible endpoint. By default that is a local [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
```

To use a hosted API instead, copy `.env.example` to `.env` in your project and set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

## Everyday use

All of these are run inside your project.

| To | Do |
|---|---|
| Add a library | `uv add <name>`, then restart `uv run gradflo start` |
| Change ports or other settings | Copy `.env.example` to `.env` and edit it |
| Find your data | The MLflow database, models and logs are in `.gradflo/` |
| Start again from nothing | Stop gradflo and delete `.gradflo/` |
| Serve a trained model | `uv run gradflo deploy <run-id> --mode realtime` (see [`docs/deploy.md`](https://github.com/nlauchande/gradflo/blob/main/docs/deploy.md#3-serving-deploy-the-trained-model-with-gradflo-deploy)) |
| Check that everything works | `uv run gradflo check` runs your script and notebook against a temporary MLflow server |
| Update gradflo | `uv lock --upgrade-package gradflo` |

XGBoost and LightGBM install the same way (`uv add xgboost`). On macOS they also need `brew install libomp`, which is why the templates use scikit-learn's own gradient boosting.

JupyterLab and MLflow listen on your machine only (`127.0.0.1`), and JupyterLab requires the token in the address that `gradflo start` prints.

## Moving off your laptop

Nothing in the templates is tied to your machine. Three things can move, independently:

- **Tracking**: set `MLFLOW_TRACKING_URI` in `.env` and everything logs to a remote MLflow server instead.
- **Training**: the same `train.py` runs on a server with `uv run`, or in a container built from your project's `Dockerfile`.
- **Serving**: `uv run gradflo deploy <run-id> --mode realtime|batch` serves a model or scores a file locally, and with `--target sagemaker` creates a SageMaker endpoint or batch transform job.

[`docs/deploy.md`](https://github.com/nlauchande/gradflo/blob/main/docs/deploy.md) has the details, including the container setup (`compose.yaml`) and SageMaker.

## Working on gradflo itself

Clone this repository only to change gradflo. `uv run pytest` runs the tests, `uv run gradflo check` runs every bundled template, and `uv run gradflo new ../scratch` creates a project that uses your clone.

### Releasing

Versions follow [SemVer](https://semver.org). Until 1.0, a minor release (0.1 to 0.2) may change behaviour and a patch release (0.1.0 to 0.1.1) only fixes things.

1. Set `version` in `pyproject.toml`, run `uv lock`, and merge that to `main`.
2. Tag the merge commit and push the tag: `git tag v0.1.0 && git push origin v0.1.0`.

The tag starts the [release workflow](https://github.com/nlauchande/gradflo/blob/main/.github/workflows/release.yml). It runs the checks on Linux, macOS and Windows, publishes the package to [PyPI](https://pypi.org/project/gradflo/) and creates a GitHub release with notes from the merged pull requests. PyPI trusts the workflow itself, so no token is stored anywhere.

## Licence

MIT. See [LICENSE](https://github.com/nlauchande/gradflo/blob/main/LICENSE).
