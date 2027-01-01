"""Tests for `gradflo deploy` that need no AWS client at all: naming, validation,
the local modes (run for real) and what a SageMaker deployment would be asked to do.
The SageMaker modes themselves run against an emulator in test_deploy_sagemaker.py."""

from __future__ import annotations

import json
import socket
import sys
import urllib.request

import mlflow
import pandas as pd
import pytest

from gradflo import cli
from gradflo import deploy as d

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    """Make any attempt to reach AWS fail loudly."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                 "AWS_PROFILE", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setitem(sys.modules, "boto3", None)  # `import boto3` raises ImportError
    monkeypatch.setitem(sys.modules, "botocore", None)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- naming ---


def test_run_id_becomes_runs_uri():
    run_id = "0123456789abcdef0123456789abcdef"
    assert d.model_uri(run_id) == f"runs:/{run_id}/model"
    assert d.model_uri(run_id, "clf") == f"runs:/{run_id}/clf"


@pytest.mark.parametrize("uri", ["runs:/abc/model", "models:/churn/3", "s3://b/m", "./model"])
def test_other_uris_pass_through(uri):
    assert d.model_uri(uri) == uri


def test_default_name_is_sagemaker_safe():
    name = d.default_name("models:/My_Churn Model/12", "realtime")
    assert name == "gradflo-realtime-my-churn-model-12"
    assert d.default_name("0123456789abcdef0123456789abcdef", "batch") == "gradflo-batch-01234567"
    assert len(d.default_name("x" * 200, "batch")) <= 63
    stamped = d.default_name("x" * 200, "batch", "20261219-062251-aa1e")
    assert len(stamped) <= 63 and stamped.endswith("-20261219-062251-aa1e")


def test_sagemaker_batch_names_are_never_reused():
    """SageMaker refuses a transform job name it has seen before."""
    def spec():
        return d.DeploySpec(run="r", mode="batch", target="sagemaker",
                            input="s3://b/in/", output="s3://b/out/")
    one, two = spec(), spec()
    assert one.deployment_name != two.deployment_name
    assert one.deployment_name == one.deployment_name  # stable within one command
    assert d.DeploySpec(run="r", mode="realtime", target="sagemaker").deployment_name \
        == "gradflo-realtime-r"  # an endpoint keeps its name, so it can be found again


# ------------------------------------------------------------ validation ---


def test_batch_needs_input():
    with pytest.raises(d.DeployError, match="--input"):
        d.validate(d.DeploySpec(run="r", mode="batch"))


def test_sagemaker_batch_needs_s3():
    spec = d.DeploySpec(run="r", mode="batch", target="sagemaker",
                        input="data.csv", output="s3://b/out/")
    with pytest.raises(d.DeployError, match="s3://"):
        d.validate(spec)


def test_cli_reports_errors_without_traceback(capsys):
    assert cli.main(["deploy", "r", "--mode", "batch"]) == 2
    assert "needs --input" in capsys.readouterr().err


# ----------------------------------------------------------------- local ---


def test_local_batch_writes_predictions(trained, tmp_path, monkeypatch):
    uri, run_id, X = trained
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    source = tmp_path / "rows.csv"
    X.head(20).to_csv(source, index=False)

    assert cli.main(["deploy", run_id, "--mode", "batch", "--input", str(source)]) == 0

    out = pd.read_csv(tmp_path / "rows.predictions.csv")
    assert len(out) == 20
    assert out["prediction"].notna().all()


def test_local_realtime_serves_predictions(trained, monkeypatch):
    uri, run_id, X = trained
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)  # the server process reads it
    spec = d.DeploySpec(run=run_id, mode="realtime", port=free_port())
    proc = d.start_local_server(spec)
    try:
        body = json.dumps({"dataframe_split": X.head(3).to_dict(orient="split")}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{spec.port}/invocations", data=body,
            headers={"Content-Type": "application/json"})
        with LOCAL.open(request, timeout=30) as response:
            predictions = json.load(response)["predictions"]
        assert len(predictions) == 3
    finally:
        d.stop_local_server(proc)
    assert proc.poll() is not None


def test_a_busy_port_is_refused_before_anything_starts(monkeypatch, capsys):
    """Otherwise the model that is already there answers, and looks like the new one."""
    monkeypatch.setattr(d.subprocess, "Popen", lambda *a, **k: pytest.fail("it started"))
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        assert cli.main(["deploy", "0" * 32, "--mode", "realtime", "--port", str(port)]) == 2
    out = capsys.readouterr()
    assert f"Port {port} is already in use" in out.err and "--port" in out.err
    assert "Serving" not in out.out


# ------------------------------------------------------------- sagemaker ---


def test_sagemaker_realtime_settings():
    spec = d.DeploySpec(run="models:/churn/3", mode="realtime", target="sagemaker",
                        region="eu-west-1", instance_type="ml.c5.xlarge", instance_count=2,
                        execution_role_arn="arn:aws:iam::123:role/sm")
    assert spec.deployment_name == "gradflo-realtime-churn-3"
    assert d.sagemaker_config(spec) == {
        "region_name": "eu-west-1", "instance_type": "ml.c5.xlarge", "instance_count": 2,
        "synchronous": True, "execution_role_arn": "arn:aws:iam::123:role/sm"}


def test_sagemaker_batch_settings():
    run_id = "0123456789abcdef0123456789abcdef"
    spec = d.DeploySpec(run=run_id, mode="batch", target="sagemaker",
                        input="s3://bucket/in/", output="s3://bucket/out/")
    kwargs = d.transform_job_kwargs(spec)
    assert kwargs["job_name"] == spec.deployment_name
    assert kwargs["job_name"].startswith("gradflo-batch-01234567-")
    assert kwargs["model_uri"] == f"runs:/{run_id}/model"
    assert kwargs["s3_input_uri"] == "s3://bucket/in/"
    assert kwargs["s3_output_path"] == "s3://bucket/out/"
    assert kwargs["content_type"] == "text/csv"
    assert kwargs["region_name"] == d.DEFAULT_REGION
    assert kwargs["synchronous"] is True and "archive" not in kwargs


@pytest.mark.parametrize("settings", [d.sagemaker_config, d.transform_job_kwargs])
def test_not_waiting_keeps_the_uploaded_model(settings):
    """MLflow refuses to start an operation it will not wait for unless told to keep
    (`archive`) what it would otherwise tidy up at the end."""
    spec = d.DeploySpec(run="r", mode="batch", target="sagemaker", wait=False,
                        input="s3://b/in/", output="s3://b/out/")
    assert settings(spec)["synchronous"] is False
    assert settings(spec)["archive"] is True


def test_sagemaker_without_the_aws_client_says_how_to_install_it(capsys):
    code = cli.main(["deploy", "models:/churn/3", "--mode", "realtime", "--target", "sagemaker",
                     "--tracking-uri", "sqlite:///:memory:"])
    assert code == 2
    assert "gradflo[server]" in capsys.readouterr().err


def test_dry_run_calls_nothing(monkeypatch, capsys):
    import mlflow.deployments
    import mlflow.sagemaker

    def boom(*a, **k):
        raise AssertionError("dry run must not deploy")

    monkeypatch.setattr(mlflow.deployments, "get_deploy_client", boom)
    monkeypatch.setattr(mlflow.sagemaker, "deploy_transform_job", boom)

    assert cli.main(["deploy", "models:/churn/3", "--mode", "realtime",
                     "--target", "sagemaker", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "sagemaker:/us-east-1" in out and "ml.m5.large" in out

    assert cli.main(["deploy", "models:/churn/3", "--mode", "realtime", "--dry-run"]) == 0
    assert "mlflow models serve" in capsys.readouterr().out.replace("-m mlflow ", "mlflow ")
