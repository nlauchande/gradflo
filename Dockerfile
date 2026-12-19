# The gradflow environment as a container image, built from the same uv.lock
# as the local environment. Used by compose.yaml and for running a template's
# script as a job:
#
#   docker build -t gradflow .
#   docker run --rm -e MLFLOW_TRACKING_URI=... gradflow python templates/regression/train.py
#
# Add optional libraries with, for example:
#   docker build --build-arg EXTRAS="--extra server --extra vision" -t gradflow .
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

# Install dependencies first so that editing code does not reinstall them.
ARG EXTRAS="--extra server"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project $EXTRAS

COPY . .
RUN uv sync --frozen --no-dev --no-cache $EXTRAS

CMD ["python", "templates/regression/train.py"]
