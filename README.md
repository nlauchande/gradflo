# gradflow

**Agentic Data Science lightweight platform.**

A local machine learning environment that starts with one command: JupyterLab, MLflow experiment tracking and the usual libraries, already wired together, plus five starter templates. The first use it is built for is data science competitions.

Status: the environment and the templates work today. The agent integration the tagline refers to is planned and not in the repo yet.

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and nothing else. uv installs Python and every library for you.

```bash
git clone https://github.com/nlauchande/gradflow
cd gradflow
uv run start.py
```

The first run downloads a little under 1 GB of libraries. After that it starts in a few seconds and prints two addresses:

- **JupyterLab**, where you work. Open `templates/regression/walkthrough.ipynb` to begin.
- **MLflow**, where every training run is recorded: parameters, metrics, plots and the trained model.

Notebooks log to MLflow with no configuration. Press Ctrl-C in the terminal to stop both.

## Templates

Each template is a folder with a script that trains and logs to MLflow, and a notebook that walks through it: look at the data, train, compare runs, load the model back and predict.

| Template | Problem | Data | Extra install |
|---|---|---|---|
| [`regression`](templates/regression) | Predict a number | Diabetes progression (bundled) | none |
| [`classification`](templates/classification) | Predict a class, with a hyperparameter sweep | Breast cancer diagnosis (bundled) | none |
| [`vision`](templates/vision) | Classify images with a small CNN | FashionMNIST (30 MB download) | `uv sync --extra vision` |
| [`llm`](templates/llm) | Prompt a language model, trace and score it | Support tickets (in the repo) | `uv sync --extra llm` |
| [`competition`](templates/competition) | Enter a competition: download data, cross-validate, tune, write a submission | Sample competition (generated); Kaggle and Numerai downloads | `uv sync --extra compete` |

To start your own project, copy a template folder and change its `load_data` function.

The scripts also run on their own. In a JupyterLab terminal:

```bash
cd templates/classification
python train.py --sweep
```

### The vision template

PyTorch is large: about 5 GB on Linux, where it includes NVIDIA GPU support. Training uses an NVIDIA or Apple GPU when there is one, otherwise the CPU (about 20 seconds per pass over the data on a 4-core machine).

### The LLM template

It talks to any OpenAI-compatible endpoint. By default that is a local [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
```

To use a hosted API instead, copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

### The competition template

One downloader covers several sources, and puts the files in `data/<source>/<name>/`:

```bash
cd templates/competition
python data.py sample                      # built-in practice competition, no account
python data.py kaggle titanic              # needs your Kaggle token, see below
python data.py numerai --file live.parquet # no account needed
```

`train.py` then scores a model with 5-fold cross-validation, writes a submission file to `submissions/`, and logs the fold scores, the submission and the model to MLflow. `--tune 30` searches for better parameters with Optuna. After you submit, `--record-score RUN_ID SCORE` stores the leaderboard score next to the local one, so you can see whether your validation can be trusted.

- **Kaggle token**: create one on your Kaggle settings page and save it as `~/.kaggle/access_token`, or put `KAGGLE_API_TOKEN=...` in `.env`. Neither is committed. Accept the competition's rules on its page before downloading.
- **More models**: `uv sync --extra boost` adds LightGBM, XGBoost and CatBoost (`--model lightgbm`). On macOS, LightGBM and XGBoost also need `brew install libomp`.
- **Limits**: the training code covers yes/no targets scored on probabilities. For Numerai only the download is covered. Uploading a submission is done on the competition's own page.

To add another source, write one function in `data.py` and decorate it with `@source`.

## Everyday use

| To | Do |
|---|---|
| Add a library | `uv add <name>`, then restart `uv run start.py` |
| Change ports or other settings | Copy `.env.example` to `.env` and edit it |
| Find your data | The MLflow database, models and logs are in `.gradflow/` |
| Start again from nothing | Stop gradflow and delete `.gradflow/` |
| Check that everything works | `uv run start.py check` runs every installed template against a temporary MLflow server |

JupyterLab and MLflow listen on your machine only (`127.0.0.1`), and JupyterLab requires the token in the address that `start.py` prints.

## Moving off your laptop

Nothing in the templates is tied to your machine. Three things can move, independently:

- **Tracking**: set `MLFLOW_TRACKING_URI` in `.env` and everything logs to a remote MLflow server instead.
- **Training**: the same `train.py` runs on a server with `uv run`, or in a container built from the `Dockerfile`.
- **Serving**: every template saves its model in MLflow's standard format, which MLflow can serve or package.

[`docs/deploy.md`](docs/deploy.md) has the details, including the container setup (`compose.yaml`) and SageMaker.

## Licence

AGPL-3.0. See [LICENSE](LICENSE).
