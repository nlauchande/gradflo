# Commands

Inside a project, run these as `uv run gradflo <command>`. JupyterLab's terminals do not need `uv run`.

A command works on the project it is run in: the nearest folder, from the current one upwards, with a `pyproject.toml`. It reads that project's `.env` first. A variable that is already set in your shell wins over `.env`.

`gradflo --version` prints the version, and `--help` works on every command.

A problem you can fix is printed as one line starting with `gradflo:`, and the exit code is 2.

## gradflo new

```text
gradflo new <folder> [--template NAME] [--no-git]
```

Creates a project in a new or empty folder, with its own git repository and first commit. The project's name comes from the folder's name. It cannot be `gradflo`.

| Option | Meaning | Default |
|---|---|---|
| `--template`, `-t` | `regression`, `classification`, `feature-store`, `vision`, `llm`, `nursery` or `agent-experiments`. See [Templates](templates.md) | Asked. Without a terminal, `regression` |
| `--no-git` | Do not create a git repository | Create one |

Before you have a project, run it with uvx:

```bash
uvx gradflo new my-project
```

The project then accepts fixes to that release series, such as `gradflo>=0.1,<0.2`. See [Update gradflo](../how-to/change-your-project.md#update-gradflo).

To try changes that are not released yet, use `uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-project`. That project follows the repository instead of the releases.

## gradflo start

```text
gradflo start [--no-browser] [--panel]
```

Starts MLflow and JupyterLab, prints their addresses and runs until Ctrl-C. If either one stops by itself, gradflo stops the other and exits with code 1.

| Option | Meaning |
|---|---|
| `--no-browser` | Do not open a browser |
| `--panel` | Also serve the [control panel](../how-to/use-the-control-panel.md), and open that instead (experimental) |

If `MLFLOW_TRACKING_URI` is set, no local MLflow is started. If a port is busy, the next free one of the 50 from there is used.

## gradflo check

```text
gradflo check [--only FOLDER ...]
```

Runs the project's script and `walkthrough.ipynb` against a temporary MLflow server, and deletes that server's data afterwards. It checks every folder in the project that has a notebook called `walkthrough.ipynb` next to a `train.py`, `evaluate.py`, `nursery.py` or `experiment.py`.

`--only` limits it to folders with these names.

It passes if both run without an error and at least one finished run with a metric was recorded. The exit code is 0 if everything passed and 1 if anything failed or nothing was found. Scripts can see that they are being checked by the variable `GRADFLO_QUICK=1`.

## gradflo deploy

```text
gradflo deploy <run> --mode realtime|batch [--target local|sagemaker] [options]
```

Serves a model, or scores a file with it.

`<run>` is an MLflow run ID or a model address: `runs:/<id>/<folder>`, `models:/<name>/<version>`, `models:/<name>@<alias>`, or a path.

| `--mode` | `--target local` | `--target sagemaker` |
|---|---|---|
| `realtime` | An HTTP server on `127.0.0.1` | A SageMaker endpoint |
| `batch` | Scores a file and writes a CSV | A SageMaker batch transform job |

**All modes**

| Option | Meaning | Default |
|---|---|---|
| `--mode` | `realtime` or `batch`. Required | |
| `--target` | `local` or `sagemaker` | `local` |
| `--name` | Name of the endpoint or job | `gradflo-<mode>-<run>`; batch jobs on SageMaker also get the time and four random characters |
| `--artifact-path` | The model's folder inside the run | `model` |
| `--tracking-uri` | The MLflow server | `MLFLOW_TRACKING_URI`, else `http://127.0.0.1:` and `MLFLOW_PORT`, or 5001 |
| `--dry-run` | Print what would happen, and stop | |

**Batch**

| Option | Meaning | Default |
|---|---|---|
| `--input` | A `.csv`, `.parquet`, `.json` or `.jsonl` file, or an `s3://` folder on SageMaker. Required | |
| `--output` | A CSV file, or an `s3://` folder on SageMaker, where it is required | `<input>.predictions.csv`, without the input's own ending |
| `--content-type` | Type of the input on SageMaker | `text/csv` |

**Real time on your machine**

| Option | Meaning | Default |
|---|---|---|
| `--port` | Port to answer on | 5050 |
| `--host` | Address to listen on | `127.0.0.1` |

The server answers `POST /invocations` and `GET /ping`. It takes `text/csv`, or `application/json` with `dataframe_split` or the other forms MLflow's scoring server accepts.

**SageMaker**

| Option | Meaning | Default |
|---|---|---|
| `--region` | AWS region | `AWS_DEFAULT_REGION`, else `us-east-1` |
| `--instance-type` | Machine type | `ml.m5.large` |
| `--instance-count` | Number of machines | 1 |
| `--execution-role-arn` | The role SageMaker runs as | Worked out by MLflow |
| `--image-url` | Serving image in ECR | The one `mlflow sagemaker build-and-push-container` pushes |
| `--bucket` | S3 bucket for the model's files | Chosen by MLflow |
| `--no-wait` | Return once SageMaker accepts the request, and keep the uploaded files | Wait |

## gradflo features

Experimental. See [Features](features.md) for the files these work on.

```text
gradflo features draft [FILE ...] [--rows FILE] [--name NAME]
gradflo features approve
gradflo features list
gradflo features use duckdb|feast
```

| Command | What it does |
|---|---|
| `draft` | Adds files and queries that are not yet in `features/features.toml`, with guesses for their keys and times. Without file names it reads every Parquet and CSV file in `data/`. It never changes what is there |
| `draft --rows FILE` | Also starts a list, from the file with one row per prediction |
| `draft --name NAME` | The name of that list. Default: the file's name and `_v1` |
| `approve` | Shows each new or changed group, checks its dates and asks for a `yes`. Needs a terminal. Exits with 1 if a group cannot be approved |
| `list` | Shows every group, its size, dates and values, and who approved it |
| `use` | Chooses what does the joins. `feast` downloads about 540 MB the first time |
