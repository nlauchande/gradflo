"""Deploy an MLflow model in real time or in batch, locally or on SageMaker.

One interface, two targets:

| mode     | local                                   | sagemaker                         |
|----------|-----------------------------------------|-----------------------------------|
| realtime | `mlflow models serve` on 127.0.0.1      | a SageMaker real-time endpoint    |
| batch    | predict a file, write a CSV             | a SageMaker batch transform job   |

This module is a thin layer over MLflow's own deployment support. The
SageMaker paths call `mlflow.deployments` and `mlflow.sagemaker`; nothing here
talks to AWS directly. AWS and MLflow errors are turned into messages that say
what to do next.
"""

from __future__ import annotations

import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from gradflo.local import free_port

MODES = ("realtime", "batch")
TARGETS = ("local", "sagemaker")
DEFAULT_REGION = "us-east-1"
DEFAULT_INSTANCE_TYPE = "ml.m5.large"

# Reach the local scoring server directly, even behind an HTTP proxy.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_RUN_ID = re.compile(r"^[0-9a-f]{32}$")


class DeployError(Exception):
    """A problem the user can fix: printed without a traceback."""


@dataclass
class DeploySpec:
    run: str
    mode: str
    target: str = "local"
    name: str | None = None
    artifact_path: str = "model"
    # Batch: a file locally, an s3:// prefix on SageMaker.
    input: str | None = None
    output: str | None = None
    content_type: str = "text/csv"
    # Local real time.
    host: str = "127.0.0.1"
    port: int = 5050
    # SageMaker.
    region: str = DEFAULT_REGION
    instance_type: str = DEFAULT_INSTANCE_TYPE
    instance_count: int = 1
    execution_role_arn: str | None = None
    image_url: str | None = None
    bucket: str | None = None
    wait: bool = True
    extra: dict = field(default_factory=dict)
    # SageMaker never lets a transform job name be used twice, so default
    # batch names end in the time the command was run (UTC) and a random tail.
    stamp: str = field(default_factory=lambda: (
        f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:4]}"))

    @property
    def model_uri(self) -> str:
        return model_uri(self.run, self.artifact_path)

    @property
    def deployment_name(self) -> str:
        unique = self.target == "sagemaker" and self.mode == "batch"
        return self.name or default_name(self.run, self.mode, self.stamp if unique else None)


def model_uri(run: str, artifact_path: str = "model") -> str:
    """Turn what the user typed into an MLflow model URI.

    A bare run ID becomes `runs:/<id>/<artifact_path>`. Anything else
    (`runs:/...`, `models:/...`, `s3://...`, a local path) is used as given.
    """
    run = run.strip()
    if _RUN_ID.match(run):
        return f"runs:/{run}/{artifact_path}"
    return run


def default_name(run: str, mode: str, stamp: str | None = None) -> str:
    """A SageMaker-safe name: letters, digits and hyphens, at most 63 chars.

    `stamp`, when given, is kept whole at the end to make the name unique.
    """
    stem = _RUN_ID.match(run.strip()) and run.strip()[:8] or run
    stem = re.sub(r"^[a-z]+:/+", "", stem)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").lower() or "model"
    suffix = f"-{stamp}" if stamp else ""
    return f"gradflo-{mode}-{slug}"[:63 - len(suffix)].rstrip("-") + suffix


def validate(spec: DeploySpec) -> None:
    if spec.mode not in MODES:
        raise DeployError(f"--mode must be one of {', '.join(MODES)}, not {spec.mode!r}.")
    if spec.target not in TARGETS:
        raise DeployError(f"--target must be one of {', '.join(TARGETS)}, not {spec.target!r}.")
    if spec.mode == "batch":
        if not spec.input:
            raise DeployError("Batch mode needs --input.")
        if spec.target == "sagemaker":
            for flag, value in (("--input", spec.input), ("--output", spec.output)):
                if not value or not value.startswith("s3://"):
                    raise DeployError(f"SageMaker batch needs {flag} as an s3:// URI.")
    if spec.target == "sagemaker" and spec.instance_count < 1:
        raise DeployError("--instance-count must be at least 1.")


# ------------------------------------------------------------------ plan ---


def sagemaker_config(spec: DeploySpec) -> dict:
    """The `config` MLflow's SageMaker deployment client takes."""
    config = {
        "region_name": spec.region,
        "instance_type": spec.instance_type,
        "instance_count": spec.instance_count,
        "synchronous": spec.wait,
        **_keep_resources_unless_waiting(spec),
    }
    for key, value in (("execution_role_arn", spec.execution_role_arn),
                       ("image_url", spec.image_url), ("bucket", spec.bucket)):
        if value:
            config[key] = value
    config.update(spec.extra)
    return config


def _keep_resources_unless_waiting(spec: DeploySpec) -> dict:
    """MLflow tidies up superseded models and uploads once an operation is
    done, so it refuses to start one it will not wait for unless told to keep
    them (`archive`)."""
    return {} if spec.wait else {"archive": True}


def transform_job_kwargs(spec: DeploySpec) -> dict:
    """Arguments for `mlflow.sagemaker.deploy_transform_job`."""
    kwargs = {
        "job_name": spec.deployment_name,
        "model_uri": spec.model_uri,
        "s3_input_data_type": "S3Prefix",
        "s3_input_uri": spec.input,
        "content_type": spec.content_type,
        "s3_output_path": spec.output,
        "split_type": "Line",
        "accept": "text/csv",
        "assemble_with": "Line",
        "region_name": spec.region,
        "instance_type": spec.instance_type,
        "instance_count": spec.instance_count,
        "synchronous": spec.wait,
        **_keep_resources_unless_waiting(spec),
    }
    for key, value in (("execution_role_arn", spec.execution_role_arn),
                       ("image_url", spec.image_url), ("bucket", spec.bucket)):
        if value:
            kwargs[key] = value
    kwargs.update(spec.extra)
    return kwargs


def serve_command(spec: DeploySpec) -> list[str]:
    return [
        sys.executable, "-m", "mlflow", "models", "serve",
        "-m", spec.model_uri, "--host", spec.host, "--port", str(spec.port),
        "--env-manager", "local",
    ]


def batch_output_path(spec: DeploySpec) -> Path:
    if spec.output:
        return Path(spec.output)
    source = Path(spec.input or "input.csv")
    return source.with_name(f"{source.stem}.predictions.csv")


def describe(spec: DeploySpec) -> str:
    """What `deploy` would do, without doing it (for --dry-run)."""
    lines = [f"model     {spec.model_uri}", f"mode      {spec.mode}",
             f"target    {spec.target}"]
    if spec.target == "local" and spec.mode == "realtime":
        lines.append(f"command   {shlex.join(serve_command(spec))}")
        lines.append(f"endpoint  http://{spec.host}:{spec.port}/invocations")
    elif spec.target == "local":
        lines.append(f"input     {spec.input}")
        lines.append(f"output    {batch_output_path(spec)}")
    elif spec.mode == "realtime":
        lines.append(f"endpoint  {spec.deployment_name}")
        lines.append("call      mlflow.deployments.get_deploy_client("
                     f"'sagemaker:/{spec.region}').create_deployment(...)")
        lines += [f"  {k} = {v!r}" for k, v in sagemaker_config(spec).items()]
    else:
        lines.append(f"job       {spec.deployment_name}")
        lines.append("call      mlflow.sagemaker.deploy_transform_job(...)")
        lines += [f"  {k} = {v!r}" for k, v in transform_job_kwargs(spec).items()
                  if k != "model_uri"]
    return "\n".join(lines)


# ----------------------------------------------------------------- local ---


def check_port(host: str, port: int) -> None:
    """Stop if something already answers there. It would pass for the new model."""
    try:
        socket.create_connection((host, port), timeout=2).close()
    except OSError:
        return
    raise DeployError(f"Port {port} is already in use, perhaps by another model you are serving. "
                      f"Stop that one, or add --port {free_port(port + 1)}.")


def start_local_server(spec: DeploySpec, timeout: float = 120) -> subprocess.Popen:
    """Start `mlflow models serve` and return once it answers /ping."""
    check_port(spec.host, spec.port)
    env = os.environ.copy()
    env["NO_PROXY"] = ",".join(filter(None, [env.get("NO_PROXY"), "127.0.0.1", "localhost"]))
    proc = subprocess.Popen(serve_command(spec), env=env, stdin=subprocess.DEVNULL)
    url = f"http://{spec.host}:{spec.port}/ping"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise DeployError(f"The model server exited with code {proc.returncode}.")
        try:
            with _LOCAL.open(url, timeout=2):
                return proc
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    stop_local_server(proc)
    raise DeployError(f"The model server did not answer at {url} within {timeout:.0f}s.")


def stop_local_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _read_table(path: Path):
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    return pd.read_csv(path)


def predict_batch_local(spec: DeploySpec) -> Path:
    """Score a local file with the model and write the predictions as CSV."""
    import mlflow.pyfunc
    import pandas as pd

    source = Path(spec.input)
    if not source.exists():
        raise DeployError(f"Input file not found: {source}")
    data = _read_table(source)
    model = mlflow.pyfunc.load_model(spec.model_uri)
    predictions = model.predict(data)
    if isinstance(predictions, pd.DataFrame):
        table = predictions
    else:
        table = pd.DataFrame({"prediction": list(predictions)})
    out = batch_output_path(spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return out


# ------------------------------------------------------------- sagemaker ---


@contextmanager
def _sagemaker_errors(spec: DeploySpec):
    """Turn the failures a first SageMaker deployment usually hits into `DeployError`s."""
    try:
        import boto3  # noqa: F401
        from botocore import exceptions as aws
    except ImportError as exc:
        raise DeployError(
            "SageMaker needs the AWS client. Install it with:  uv add 'gradflo[server]'") from exc
    from mlflow.exceptions import MlflowException

    name = spec.deployment_name
    try:
        yield
    except aws.NoCredentialsError as exc:
        raise DeployError(
            "No AWS credentials found. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, "
            "run `aws configure`, or use an IAM role.") from exc
    except aws.ClientError as exc:
        error = exc.response.get("Error", {})
        if error.get("Code") == "RepositoryNotFoundException":
            raise DeployError(
                f"MLflow's serving image is not in ECR in {spec.region}. Push it once with "
                "`uv run mlflow sagemaker build-and-push-container`, or pass --image-url.") from exc
        if exc.operation_name == "GetRole" and not spec.execution_role_arn:
            raise DeployError(
                "Could not work out which IAM role SageMaker should run as. "
                "Pass --execution-role-arn arn:aws:iam::<account>:role/<role>.") from exc
        raise DeployError(
            f"AWS refused {exc.operation_name}: {error.get('Message') or exc}") from exc
    except aws.BotoCoreError as exc:
        raise DeployError(f"Could not reach AWS: {exc}") from exc
    except MlflowException as exc:
        if "already exists" in exc.message and spec.mode == "realtime":
            raise DeployError(
                f"An endpoint called {name} already exists in {spec.region}. Pass --name to "
                "create another, or delete that endpoint first.") from exc
        if "already exists" in exc.message:
            raise DeployError(
                f"A transform job called {name} already exists in {spec.region}, and SageMaker "
                "never reuses a job name. Pass a different --name.") from exc
        raise DeployError(exc.message) from exc


def deploy_sagemaker_realtime(spec: DeploySpec) -> dict:
    with _sagemaker_errors(spec):
        from mlflow.deployments import get_deploy_client

        client = get_deploy_client(f"sagemaker:/{spec.region}")
        return client.create_deployment(
            name=spec.deployment_name, model_uri=spec.model_uri, config=sagemaker_config(spec))


def deploy_sagemaker_batch(spec: DeploySpec) -> None:
    with _sagemaker_errors(spec):
        import mlflow.sagemaker

        mlflow.sagemaker.deploy_transform_job(**transform_job_kwargs(spec))
