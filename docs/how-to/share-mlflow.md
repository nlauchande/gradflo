# Log to a shared MLflow server

Use this when a team wants its runs in one place, or when you train on several machines.

## Point the project at the server

Put the address in `.env`:

```bash
MLFLOW_TRACKING_URI=https://mlflow.example.com
```

If the server needs a login, add:

```bash
MLFLOW_TRACKING_USERNAME=<name>
MLFLOW_TRACKING_PASSWORD=<password>
```

Start gradflo again. It no longer starts an MLflow of its own, and its **MLflow** line says `remote, from MLFLOW_TRACKING_URI`. Notebooks, JupyterLab terminals and `gradflo deploy` all use the shared server. Nothing in your code changes.

Runs you already have stay in `.gradflo/` and are not copied. To see them again, take the line out of `.env` and restart.

`uv run gradflo check` always uses a temporary server of its own, so it never adds test runs to the shared one.

## Use SageMaker's managed MLflow

Install AWS's plugin:

```bash
uv add sagemaker-mlflow
```

and use the tracking server's ARN as the address:

```bash
MLFLOW_TRACKING_URI=arn:aws:sagemaker:<region>:<account>:mlflow-tracking-server/<name>
AWS_DEFAULT_REGION=<region>
```

AWS credentials are found the usual way: environment variables, `aws configure` or an IAM role.

> This part follows AWS's and MLflow's instructions. It has not been tried against a real AWS account.

## You do not have a server yet

[Run the whole stack in containers](run-in-containers.md) sets one up, with a Postgres database behind it.
