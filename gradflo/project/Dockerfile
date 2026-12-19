# This project as a container image, built from the same uv.lock as your
# local environment. Used by compose.yaml and for running the script as a job:
#
#   docker build -t {{name}} .
#   docker run --rm -e MLFLOW_TRACKING_URI=... {{name}}
#
# uv.lock is written the first time you run `uv run gradflo start`.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
{{docker_git}}
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

# Install dependencies first so that editing code does not reinstall them.
# The server group adds the drivers MLflow needs for Postgres and S3.
ARG GROUPS="--group server"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache $GROUPS

COPY . .

CMD ["python", "{{script}}"]
