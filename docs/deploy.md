# Moving off your laptop

The local setup is `uv run gradflo start` inside your project. This page covers what to do when one machine is no longer enough. Three things can move, and they move independently.

## 1. Tracking: log to a shared MLflow server

Set the server's address in `.env`:

```bash
MLFLOW_TRACKING_URI=https://mlflow.example.com
```

`uv run gradflo start` then skips the local MLflow server and JupyterLab logs to the remote one. Notebooks and scripts do not change. If the server needs a login, also set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`.

Runs already recorded in the local `.gradflo/` store stay there. They are not copied to the remote server.

### SageMaker managed MLflow

Install AWS's plugin, then use the tracking server's ARN as the address:

```bash
uv add sagemaker-mlflow
```

```bash
MLFLOW_TRACKING_URI=arn:aws:sagemaker:<region>:<account>:mlflow-tracking-server/<name>
AWS_DEFAULT_REGION=<region>
```

AWS credentials are read the usual way (environment, `aws configure` or an IAM role). This path is documented from the MLflow and AWS instructions and has not been exercised by gradflo's tests.

## 2. Training: run the same script somewhere bigger

Your project's `train.py` is a plain script, and `uv.lock` pins the environment, so a run on another machine uses the same library versions as your laptop. Commit `uv.lock` and push your project to your own git remote first.

On any Linux server:

```bash
git clone https://github.com/<you>/my-project
cd my-project
MLFLOW_TRACKING_URI=https://mlflow.example.com uv run train.py
```

As a container, for a job runner, Kubernetes or a SageMaker training job, use the `Dockerfile` in your project:

```bash
docker build -t my-project .
```

```bash
docker run --rm -e MLFLOW_TRACKING_URI=https://mlflow.example.com my-project
```

The image holds everything in your `pyproject.toml`, plus the `server` group (the Postgres and S3 drivers the MLflow server needs). The image and the compose stack below are built from the project's files but have not been built in gradflo's tests.

## 3. Serving: deploy the trained model with `gradflo deploy`

Every template logs its model in MLflow's standard format. `gradflo deploy` takes a run ID from the MLflow UI (or any model URI, such as `models:/<name>/<version>`) and deploys it in one of two modes, with the same flags locally and on SageMaker.

| `--mode` | `--target local` (the default) | `--target sagemaker` |
|---|---|---|
| `realtime` | an HTTP scoring server on `127.0.0.1` | a SageMaker real-time endpoint |
| `batch` | scores a CSV, Parquet or JSON file and writes a CSV | a SageMaker batch transform job |

It reads models from `MLFLOW_TRACKING_URI`, or from the local gradflo server (`uv run gradflo start`) when that is not set. Pass `--tracking-uri` to choose another.

### Locally

```bash
uv run gradflo deploy <run-id> --mode realtime            # serves on http://127.0.0.1:5050/invocations
uv run gradflo deploy <run-id> --mode batch --input rows.csv   # writes rows.predictions.csv
```

The real-time server takes the same JSON as MLflow's scoring server:

```bash
curl http://127.0.0.1:5050/invocations -H 'Content-Type: application/json' \
  -d '{"dataframe_split": {"columns": ["age", "sex", ...], "data": [[0.03, 0.05, ...]]}}'
```

### On SageMaker

`gradflo` hands the request to MLflow's SageMaker support (`mlflow.deployments` for endpoints, `mlflow.sagemaker.deploy_transform_job` for batch), so the AWS setup is MLflow's:

1. Install the AWS client: `uv add 'gradflo[server]'`.
2. Push MLflow's serving image to ECR once: `uv run mlflow sagemaker build-and-push-container`.
3. Have AWS credentials and a SageMaker execution role.

```bash
uv run gradflo deploy <run-id> --mode realtime --target sagemaker \
  --region eu-west-1 --execution-role-arn arn:aws:iam::<account>:role/<role>

uv run gradflo deploy <run-id> --mode batch --target sagemaker \
  --input s3://my-bucket/scoring/in/ --output s3://my-bucket/scoring/out/ \
  --region eu-west-1 --execution-role-arn arn:aws:iam::<account>:role/<role>
```

Add `--dry-run` to print the endpoint or job name and every setting without calling AWS. `--instance-type`, `--instance-count`, `--image-url`, `--bucket` and `--no-wait` are also available; see `uv run gradflo deploy --help`.

Things to know:

- **Names.** An endpoint is called `gradflo-realtime-<run>` unless you pass `--name`. Deploying the same run again is refused while that endpoint exists: pass `--name` or delete the endpoint first. A batch job gets a new name every time (`gradflo-batch-<run>-<time>`), because SageMaker never reuses a job name.
- **Clean-up.** A batch job that gradflo waits for removes its temporary SageMaker model and uploaded model files when it finishes. With `--no-wait` they are kept, and an endpoint keeps its model and files for as long as it exists. gradflo does not delete endpoints; an endpoint is billed until you delete it in AWS.
- **If it stops early.** A missing serving image, execution role, AWS client or credentials each give a one-line message that says what to do.

How this is tested: the SageMaker modes run in the test suite against [moto](https://docs.getmoto.org), an emulator of SageMaker, S3, ECR, IAM and STS, so the requests are ones AWS accepts and the right resources are created. The emulator starts no containers. Predictions from a live endpoint or transform job have not yet been checked on a real AWS account.

### Without gradflo

The same model also works with MLflow's own commands, for example to build a container image you can run anywhere:

```bash
mlflow models build-docker -m runs:/<run-id>/model -n my-model
```

## The whole stack in containers

The `compose.yaml` in your project runs JupyterLab, MLflow and Postgres from the same `uv.lock`. Use it on a server, or locally if you prefer containers.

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
