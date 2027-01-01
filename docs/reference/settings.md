# Settings

Put settings in a file called `.env` in your project, one `NAME=value` per line. `.env.example` has most of them, ready to copy. Every one is optional. A variable set in your shell wins over `.env`. Restart gradflo after a change.

## Ports

| Setting | Meaning | Default |
|---|---|---|
| `JUPYTER_PORT` | JupyterLab | 8888 |
| `MLFLOW_PORT` | The local MLflow server | 5001 |
| `PANEL_PORT` | The control panel, with `--panel` | 8787 |

With `gradflo start`, a busy port means that the next free one is used.

## MLflow

| Setting | Meaning | Default |
|---|---|---|
| `MLFLOW_TRACKING_URI` | A shared MLflow server. When set, no local one is started | A local server |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Login for that server | None |
| `MLFLOW_SERVER_ENABLE_JOB_EXECUTION` | `true` starts MLflow's background workers, which a few of its features for language models need. They use about 2 GB of memory | `false` |

## JupyterLab

| Setting | Meaning | Default |
|---|---|---|
| `JUPYTER_TOKEN` | The token in JupyterLab's and the panel's address. Required for `docker compose` | Made once and kept in `.gradflo/jupyter_token` |

## Language models

For the `llm` template:

| Setting | Meaning | Default |
|---|---|---|
| `LLM_BASE_URL` | Any service that speaks the OpenAI API | `http://localhost:11434/v1` (Ollama) |
| `LLM_API_KEY` | Its key | `ollama`, which Ollama ignores |
| `LLM_MODEL` | The model's name | `llama3.2` |

For the `nursery` template, as names Claude Code knows, with `/no-thinking` added to turn extended thinking off:

| Setting | Meaning | Default |
|---|---|---|
| `NURSERY_AGENT` | The model the prompt is grown for | `claude-haiku-4-5/no-thinking` |
| `NURSERY_STRONGER` | The one the cases are checked against | `haiku` |
| `NURSERY_GARDENER` | The one that writes variants | `sonnet` |

## Containers

Read by `compose.yaml` only:

| Setting | Meaning | Default |
|---|---|---|
| `POSTGRES_PASSWORD` | Password of the stack's database | `mlflow` |
| `MLFLOW_BACKEND_STORE_URI` | Another database for MLflow | The stack's Postgres |
| `MLFLOW_ARTIFACTS_DESTINATION` | Where models and plots are kept, such as `s3://my-bucket/mlflow` | A Docker volume |
| `MLFLOW_ALLOWED_HOSTS` | Names the MLflow server may be reached under | `mlflow:5000,localhost:*,127.0.0.1:*` |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | Credentials for the bucket | None |

## AWS

| Setting | Meaning | Default |
|---|---|---|
| `AWS_DEFAULT_REGION` | Region for `gradflo deploy --target sagemaker` and for the bucket | `us-east-1` for `deploy` |
