# Moving off your laptop

The local setup is `uv run start.py`. This page covers what to do when one machine is no longer enough. Three things can move, and they move independently.

## 1. Tracking: log to a shared MLflow server

Set the server's address in `.env`:

```bash
MLFLOW_TRACKING_URI=https://mlflow.example.com
```

`uv run start.py` then skips the local MLflow server and JupyterLab logs to the remote one. Notebooks and scripts do not change. If the server needs a login, also set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`.

Runs already recorded in the local `.gradflow/` store stay there. They are not copied to the remote server.

### SageMaker managed MLflow

Install AWS's plugin, then use the tracking server's ARN as the address:

```bash
uv add sagemaker-mlflow
```

```bash
MLFLOW_TRACKING_URI=arn:aws:sagemaker:<region>:<account>:mlflow-tracking-server/<name>
AWS_DEFAULT_REGION=<region>
```

AWS credentials are read the usual way (environment, `aws configure` or an IAM role). This path is documented from the MLflow and AWS instructions and has not been exercised from this repo.

## 2. Training: run the same script somewhere bigger

Each template's `train.py` is a plain script, and `uv.lock` pins the environment, so a run on another machine uses the same library versions as your laptop.

On any Linux server:

```bash
git clone https://github.com/nlauchande/gradflow
cd gradflow
MLFLOW_TRACKING_URI=https://mlflow.example.com uv run templates/regression/train.py
```

As a container, for a job runner, Kubernetes or a SageMaker training job:

```bash
docker build -t gradflow .
```

```bash
docker run --rm -e MLFLOW_TRACKING_URI=https://mlflow.example.com gradflow python templates/regression/train.py
```

The image holds the base environment. Add optional libraries at build time:

```bash
docker build --build-arg EXTRAS="--extra server --extra vision" -t gradflow .
```

## 3. Serving: use the trained model

Every template logs its model in MLflow's standard format. With a run ID from the MLflow UI:

```bash
mlflow models serve -m runs:/<run-id>/model --port 8000 --env-manager local
```

```bash
mlflow models build-docker -m runs:/<run-id>/model -n my-model
```

The first serves the model over HTTP from your environment. The second builds a container image you can run anywhere. `mlflow deployments` can deploy the same model to SageMaker.

## The whole stack in containers

`compose.yaml` runs JupyterLab, MLflow and Postgres from the same `uv.lock`. Use it on a server, or locally if you prefer containers.

```bash
cp .env.example .env
```

Set `JUPYTER_TOKEN` in `.env` to a long random string, then:

```bash
docker compose up --build
```

JupyterLab is on port 8888 and MLflow on port 5001, both bound to `127.0.0.1`.

By default the database and the models live in Docker volumes on that machine. To make them durable, point the stack at a managed Postgres and a bucket in `.env`:

```bash
MLFLOW_BACKEND_STORE_URI=postgresql://user:password@host:5432/mlflow
MLFLOW_ARTIFACTS_DESTINATION=s3://my-bucket/mlflow
```

MLflow serves artifacts through its own API, so only the MLflow container needs the bucket credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, or an instance role).

### Before exposing it to a network

This stack has no user accounts and no TLS. The ports are bound to `127.0.0.1` on purpose.

- To reach a server's stack from your laptop, use an SSH tunnel: `ssh -L 8888:127.0.0.1:8888 -L 5001:127.0.0.1:5001 user@server`.
- To share it with a team, put it behind a reverse proxy that adds TLS and authentication, and add your domain to `MLFLOW_ALLOWED_HOSTS` in `.env`.
- Change `POSTGRES_PASSWORD` from its default.
- On a Linux host, files created from JupyterLab in the container are owned by root.
