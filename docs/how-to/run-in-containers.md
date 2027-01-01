# Run the whole stack in containers

Your project's `compose.yaml` runs JupyterLab, MLflow and a Postgres database together. Use it on a server, or on your own machine if you prefer containers. You need Docker with Compose.

On a laptop, `uv run gradflo start` is simpler.

## Start it

```bash
cp .env.example .env
```

In `.env`, remove the `#` from `JUPYTER_TOKEN` and set it to a long random string. While you are there, do the same for `POSTGRES_PASSWORD`. If `uv.lock` is not in the folder yet, run `uv lock`. Then:

```bash
docker compose up --build
```

JupyterLab is at `http://127.0.0.1:8888/lab?token=<your token>` and MLflow at `http://127.0.0.1:5001`. Change `JUPYTER_PORT` and `MLFLOW_PORT` in `.env` if those are taken. Here a busy port is an error, and gradflo does not pick another.

To stop, press Ctrl-C, or run `docker compose down`. Your runs are kept in Docker volumes. `docker compose down --volumes` deletes them.

## Reach it from your laptop

The ports answer only on the server itself, on purpose, because the stack has no user accounts and no encryption. Use an SSH tunnel:

```bash
ssh -L 8888:127.0.0.1:8888 -L 5001:127.0.0.1:5001 user@server
```

Then open the same two addresses on your laptop.

## Share it with a team

Put it behind a reverse proxy that adds HTTPS and a login. Then tell MLflow which names it may be reached under, in `.env`:

```bash
MLFLOW_ALLOWED_HOSTS=mlflow.example.com,mlflow:5000,localhost:*,127.0.0.1:*
```

Keep `mlflow:5000` in the list. JupyterLab uses that name to reach MLflow inside the stack.

## Keep the data somewhere safer

By default the database and the models live in Docker volumes on that one machine. To use a managed database and a bucket instead, set these in `.env`:

```bash
MLFLOW_BACKEND_STORE_URI=postgresql://user:password@host:5432/mlflow
MLFLOW_ARTIFACTS_DESTINATION=s3://my-bucket/mlflow
AWS_ACCESS_KEY_ID=<key>
AWS_SECRET_ACCESS_KEY=<secret>
AWS_DEFAULT_REGION=<region>
```

Only the MLflow container needs the bucket's credentials. On AWS, an instance role can take their place.

## Good to know

- On a Linux host, files you create from JupyterLab in the container belong to root.
- Your project folder is shared with the container, so edits on either side show up on the other.
