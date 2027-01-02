# gradflo

A local machine learning environment that starts with one command: JupyterLab, MLflow experiment tracking and the usual libraries, already wired together, plus seven starter templates.

Website: <https://nlauchande.github.io/gradflo/>

Documentation: <https://nlauchande.github.io/gradflo/docs/>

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
| [`feature-store`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/feature-store) | Predict late flights from an approved list of features (experimental) | New York flights, 2013 (in the project) | none |
| [`vision`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/vision) | Classify images with a small CNN | FashionMNIST (30 MB download) | PyTorch, installed for you |
| [`llm`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/llm) | Prompt a language model, trace and score it | Support tickets (in the project) | `openai`, installed for you |
| [`nursery`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/nursery) | Grow an agent's prompt with evals | Made-up returns requests (in the project) | none. Real runs call models through Claude Code |
| [`agent-experiments`](https://github.com/nlauchande/gradflo/tree/main/gradflo/templates/agent-experiments) | Run a coding agent many times and compare setups | Three small coding tasks (in the project) | none. Real runs need Claude Code |

To make the project yours, change the `load_data` function in `train.py`.

The scripts also run on their own. In a JupyterLab terminal:

```bash
python train.py --sweep
```

### The feature store

This is experimental. It keeps one approved list of features that every model in a project draws from, and gives each row the values that were known at its date:

```python
from gradflo.features import load

flights = load("flight_delay_v1")                  # the training table
mine = load("flight_delay_v1", rows=my_flights)    # your own rows and dates
```

It works in any project: put Parquet or CSV files in `data/`, run `uv run gradflo features draft` and then `uv run gradflo features approve`. DuckDB does the joins, and Feast can do them instead. [`docs/features.md`](https://github.com/nlauchande/gradflo/blob/main/docs/features.md) has the details.

### The vision template

PyTorch is large: about 5 GB on Linux, where it includes NVIDIA GPU support. Training uses an NVIDIA or Apple GPU when there is one, otherwise the CPU (about 20 seconds per pass over the data on a 4-core machine).

### The LLM template

It talks to any OpenAI-compatible endpoint. By default that is a local [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
```

To use a hosted API instead, copy `.env.example` to `.env` in your project and set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

### The nursery template

It improves an agent's prompt in stages and keeps the family tree of every version: its parent, its score and why it was kept or dropped.

| Stage | What happens |
|---|---|
| Seed | A weak first prompt is scored on the training cases |
| Sprout | A stronger model reads what the best prompt gets wrong and writes variants |
| Prune | A variant is kept only if it clearly beats its parent |
| Harden | The survivor meets cases it has never seen. What it fails becomes training cases |
| Graduate | Your sign-off. Nothing does it for you |

```bash
python nursery.py evals
```

```bash
python nursery.py grow
```

Prompts are files and every stage is a git commit, and every scoring pass is an MLflow run. `python nursery.py` with nothing after it is a practice run that needs no model. [`docs/agent-nursery.md`](https://github.com/nlauchande/gradflo/blob/main/docs/agent-nursery.md) shows a real run.

### The agent experiments template

It answers questions such as "do these instructions help?" or "does a small model with a review step do as well as a large one?". It runs a coding agent many times under each setup, scores every run with hidden tests, and shows each difference next to the spread between identical runs, so you can tell a real one from luck.

```bash
python experiment.py                    # the example, with a fake agent: no model, no cost
python experiment.py run --dry-run      # what would run, and the most it can cost
python experiment.py run --max-runs 3   # a short pilot
python experiment.py run --cap 25       # the rest, up to 25 USD in all
```

Each run is recorded in MLflow with its score, cost, tokens, time and a trace. [`docs/agent-experiments.md`](https://github.com/nlauchande/gradflo/blob/main/docs/agent-experiments.md) explains the settings, the report, how to call it from another program, and which MLflow features it uses.

## Everyday use

All of these are run inside your project.

| To | Do |
|---|---|
| Add a library | `uv add <name>`, then restart `uv run gradflo start` |
| Change ports or other settings | Copy `.env.example` to `.env` and edit it |
| Find your data | The MLflow database, models and logs are in `.gradflo/` |
| Start again from nothing | Stop gradflo and delete `.gradflo/` |
| See what is running, deploy a run or stop everything from a page | `uv run gradflo start --panel` (experimental, see [below](https://github.com/nlauchande/gradflo#the-control-panel)) |
| Keep one approved list of features | `uv run gradflo features draft`, then `approve` and `list` (experimental, see [`docs/features.md`](https://github.com/nlauchande/gradflo/blob/main/docs/features.md)) |
| Serve a trained model | `uv run gradflo deploy <run-id> --mode realtime` (see [`docs/deploy.md`](https://github.com/nlauchande/gradflo/blob/main/docs/deploy.md#3-serving-deploy-the-trained-model-with-gradflo-deploy)) |
| Check that everything works | `uv run gradflo check` runs your script and notebook against a temporary MLflow server |
| Update gradflo | `uv lock --upgrade-package gradflo` |

XGBoost and LightGBM install the same way (`uv add xgboost`). On macOS they also need `brew install libomp`, which is why the templates use scikit-learn's own gradient boosting.

JupyterLab and MLflow listen on your machine only (`127.0.0.1`), and JupyterLab requires the token in the address that `gradflo start` prints.

### The control panel

This is experimental. `uv run gradflo start --panel` also prints a **Panel** address and opens it instead of JupyterLab:

![The gradflo control panel](https://raw.githubusercontent.com/nlauchande/gradflo/main/docs/images/panel.png)

It shows whether JupyterLab and MLflow are running, with a button to open each, lists your recent MLflow runs, and has a **Stop gradflo** button that does what Ctrl-C does. **Docs** opens the [documentation](https://nlauchande.github.io/gradflo/docs/). **Deploy** on a run serves its model on your machine, the same as `gradflo deploy <run-id> --mode realtime`, on port 5050 or the next free one. Batch predictions and SageMaker stay on the command line.

If the project has [features](https://github.com/nlauchande/gradflo/blob/main/docs/features.md), the panel lists them: what each is, where it comes from, who approved it, how much of it is empty, and its newest rows. **Start DuckDB UI** opens DuckDB's own page over the same data, for looking further with SQL.

![Features in the control panel](https://raw.githubusercontent.com/nlauchande/gradflo/main/docs/images/panel-features.png)

The panel listens on `127.0.0.1` only and needs the same token as JupyterLab, which is in the address. Set `PANEL_PORT` in `.env` to change its port (8787).

## Moving off your laptop

Nothing in the templates is tied to your machine. Three things can move, independently:

- **Tracking**: set `MLFLOW_TRACKING_URI` in `.env` and everything logs to a remote MLflow server instead.
- **Training**: the same `train.py` runs on a server with `uv run`, or in a container built from your project's `Dockerfile`.
- **Serving**: `uv run gradflo deploy <run-id> --mode realtime|batch` serves a model or scores a file locally, and with `--target sagemaker` creates a SageMaker endpoint or batch transform job.

[`docs/deploy.md`](https://github.com/nlauchande/gradflo/blob/main/docs/deploy.md) has the details, including the container setup (`compose.yaml`) and SageMaker.

## Working on gradflo itself

Clone this repository only to change gradflo. `uv run pytest` runs the tests, `uv run gradflo check` runs every bundled template, and `uv run gradflo new ../scratch` creates a project that uses your clone. The [documentation](https://github.com/nlauchande/gradflo/blob/main/docs/index.md) is Markdown in `docs/`; `uv run docs/build.py _site` builds the website with it and checks every link.

### Releasing

Versions follow [SemVer](https://semver.org). Until 1.0, a minor release (0.1 to 0.2) may change behaviour and a patch release (0.1.0 to 0.1.1) only fixes things.

1. Set `version` in `pyproject.toml`, run `uv lock`, and merge that to `main`.
2. Tag the merge commit and push the tag: `git tag v0.1.0 && git push origin v0.1.0`.

The tag starts the [release workflow](https://github.com/nlauchande/gradflo/blob/main/.github/workflows/release.yml). It runs the checks on Linux, macOS and Windows, publishes the package to [PyPI](https://pypi.org/project/gradflo/) and creates a GitHub release with notes from the merged pull requests. PyPI trusts the workflow itself, so no token is stored anywhere.

## Licence

MIT. See [LICENSE](https://github.com/nlauchande/gradflo/blob/main/LICENSE).
