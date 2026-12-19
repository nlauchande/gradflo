"""Tests for `gradflo deploy`. They need no cloud credentials and make no AWS calls:
local modes run for real, SageMaker modes are checked at MLflow's boundary."""

from __future__ import annotations

import json
import socket
import sys
import urllib.request

import mlflow
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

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


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A small model logged to a throwaway MLflow store: (tracking_uri, run_id, X)."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("gradflo-test", artifact_location=(root / "artifacts").as_uri())
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    with mlflow.start_run(experiment_id=exp) as run:
        mlflow.sklearn.log_model(Ridge().fit(X, y), name="model", input_example=X.head(3))
    return uri, run.info.run_id, X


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


# ------------------------------------------------------------- sagemaker ---


def test_sagemaker_realtime_calls_mlflow_client(monkeypatch):
    calls = {}

    class FakeClient:
        def create_deployment(self, **kwargs):
            calls["create"] = kwargs
            return {"name": kwargs["name"]}

    def fake_get_deploy_client(target):
        calls["target"] = target
        return FakeClient()

    import mlflow.deployments
    monkeypatch.setattr(mlflow.deployments, "get_deploy_client", fake_get_deploy_client)

    code = cli.main([
        "deploy", "models:/churn/3", "--mode", "realtime", "--target", "sagemaker",
        "--region", "eu-west-1", "--instance-type", "ml.c5.xlarge", "--instance-count", "2",
        "--execution-role-arn", "arn:aws:iam::123:role/sm", "--tracking-uri", "sqlite:///:memory:",
    ])

    assert code == 0
    assert calls["target"] == "sagemaker:/eu-west-1"
    assert calls["create"] == {
        "name": "gradflo-realtime-churn-3",
        "model_uri": "models:/churn/3",
        "config": {"region_name": "eu-west-1", "instance_type": "ml.c5.xlarge",
                   "instance_count": 2, "synchronous": True,
                   "execution_role_arn": "arn:aws:iam::123:role/sm"},
    }


def test_sagemaker_batch_calls_transform_job(monkeypatch):
    calls = {}
    import mlflow.sagemaker
    monkeypatch.setattr(mlflow.sagemaker, "deploy_transform_job",
                        lambda **kwargs: calls.update(kwargs))

    run_id = "0123456789abcdef0123456789abcdef"
    code = cli.main([
        "deploy", run_id, "--mode", "batch", "--target", "sagemaker",
        "--input", "s3://bucket/in/", "--output", "s3://bucket/out/", "--no-wait",
        "--tracking-uri", "sqlite:///:memory:",
    ])

    assert code == 0
    assert calls["job_name"] == "gradflo-batch-01234567"
    assert calls["model_uri"] == f"runs:/{run_id}/model"
    assert calls["s3_input_uri"] == "s3://bucket/in/"
    assert calls["s3_output_path"] == "s3://bucket/out/"
    assert calls["content_type"] == "text/csv"
    assert calls["synchronous"] is False
    assert calls["region_name"] == d.DEFAULT_REGION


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
