"""`gradflo deploy --target sagemaker`, run for real against an AWS emulator.

moto stands in for SageMaker, S3, ECR, IAM and STS inside the test process, so
these tests need no AWS account and make no network calls. They show that the
requests gradflo and MLflow send are ones AWS accepts, and what ends up in the
account. The emulator starts no containers, so they cannot show that a live
endpoint or transform job returns predictions.
"""

from __future__ import annotations

import boto3
import mlflow
import pytest
from moto import mock_aws

from gradflo import cli

REGION = "eu-west-1"
ACCOUNT = "123456789012"  # moto's account
DEFAULT_BUCKET = f"mlflow-sagemaker-{REGION}-{ACCOUNT}"  # MLflow's default for model files
ROLE = f"arn:aws:iam::{ACCOUNT}:role/sagemaker-execution"


@pytest.fixture
def aws(monkeypatch, trained):
    """An empty emulated AWS account; the model to deploy is in the local MLflow store."""
    uri, _, _ = trained
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with mock_aws():
        yield


@pytest.fixture
def account(aws):
    """The emulated account after the one-off setup docs/deploy.md asks for:
    an execution role, and MLflow's serving image repository in ECR."""
    boto3.client("iam", region_name=REGION).create_role(
        RoleName="sagemaker-execution", AssumeRolePolicyDocument="{}")
    boto3.client("ecr", region_name=REGION).create_repository(repositoryName="mlflow-pyfunc")


def deploy(run_id: str, *args: str) -> int:
    return cli.main(["deploy", run_id, "--target", "sagemaker", "--region", REGION, *args])


def endpoint_model(name: str) -> tuple[dict, dict, dict]:
    """The endpoint, its one production variant and the model behind it."""
    sm = boto3.client("sagemaker", region_name=REGION)
    endpoint = sm.describe_endpoint(EndpointName=name)
    variant = sm.describe_endpoint_config(
        EndpointConfigName=endpoint["EndpointConfigName"])["ProductionVariants"][0]
    return endpoint, variant, sm.describe_model(ModelName=variant["ModelName"])


def s3_keys(bucket: str) -> list[str]:
    listing = boto3.client("s3", region_name=REGION).list_objects_v2(Bucket=bucket)
    return [item["Key"] for item in listing.get("Contents", [])]


# -------------------------------------------------------------- real time ---


def test_realtime_creates_an_endpoint(account, trained, capsys):
    _, run_id, _ = trained
    name = f"gradflo-realtime-{run_id[:8]}"

    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE) == 0

    assert f"{name} in {REGION} is in service" in capsys.readouterr().out
    endpoint, variant, model = endpoint_model(name)
    assert endpoint["EndpointStatus"] == "InService"
    assert (variant["InstanceType"], variant["InitialInstanceCount"]) == ("ml.m5.large", 1)
    assert model["ExecutionRoleArn"] == ROLE
    container = model["PrimaryContainer"]
    assert container["Image"] == (
        f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/mlflow-pyfunc:{mlflow.__version__}")
    # The model files were packed and uploaded to MLflow's default bucket.
    assert container["ModelDataUrl"].startswith(f"s3://{DEFAULT_BUCKET}/")
    assert container["ModelDataUrl"].removeprefix(f"s3://{DEFAULT_BUCKET}/") in s3_keys(DEFAULT_BUCKET)


def test_realtime_uses_the_bucket_image_and_instances_you_give(account, trained):
    _, run_id, _ = trained
    boto3.client("s3", region_name=REGION).create_bucket(
        Bucket="my-models", CreateBucketConfiguration={"LocationConstraint": REGION})
    image = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/my-serving:7"

    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE, "--name", "churn",
                  "--bucket", "my-models", "--image-url", image,
                  "--instance-type", "ml.c5.xlarge", "--instance-count", "2") == 0

    _, variant, model = endpoint_model("churn")
    assert (variant["InstanceType"], variant["InitialInstanceCount"]) == ("ml.c5.xlarge", 2)
    assert model["PrimaryContainer"]["Image"] == image
    assert model["PrimaryContainer"]["ModelDataUrl"].startswith("s3://my-models/churn-model-")


def test_realtime_without_waiting(account, trained, capsys):
    _, run_id, _ = trained
    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE,
                  "--name", "later", "--no-wait") == 0
    assert "later in eu-west-1 is being created" in capsys.readouterr().out
    assert endpoint_model("later")[0]["EndpointName"] == "later"


def test_realtime_twice_explains_the_name_is_taken(account, trained, capsys):
    _, run_id, _ = trained
    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE) == 0
    capsys.readouterr()

    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE) == 2
    error = capsys.readouterr().err
    assert "already exists" in error and "--name" in error and "Traceback" not in error


# ------------------------------------------------------------------ batch ---


BATCH = ("--mode", "batch", "--execution-role-arn", ROLE,
         "--input", "s3://scoring/in/", "--output", "s3://scoring/out/")


@pytest.fixture
def scoring_bucket(account):
    boto3.client("s3", region_name=REGION).create_bucket(
        Bucket="scoring", CreateBucketConfiguration={"LocationConstraint": REGION})


def transform_jobs() -> list[dict]:
    sm = boto3.client("sagemaker", region_name=REGION)
    return [sm.describe_transform_job(TransformJobName=job["TransformJobName"])
            for job in sm.list_transform_jobs()["TransformJobSummaries"]]


def test_batch_runs_a_transform_job_and_tidies_up(scoring_bucket, trained, capsys):
    _, run_id, _ = trained

    assert deploy(run_id, *BATCH) == 0

    (job,) = transform_jobs()
    assert job["TransformJobName"].startswith(f"gradflo-batch-{run_id[:8]}-")
    assert f"{job['TransformJobName']} finished" in capsys.readouterr().out
    assert job["TransformJobStatus"] == "Completed"
    assert job["TransformInput"]["DataSource"]["S3DataSource"] == {
        "S3DataType": "S3Prefix", "S3Uri": "s3://scoring/in/"}
    assert job["TransformInput"]["ContentType"] == "text/csv"
    assert job["TransformOutput"]["S3OutputPath"] == "s3://scoring/out/"
    assert job["TransformResources"] == {"InstanceType": "ml.m5.large", "InstanceCount": 1}
    # Once the job is done, the temporary model and its uploaded files are removed.
    assert boto3.client("sagemaker", region_name=REGION).list_models()["Models"] == []
    assert s3_keys(DEFAULT_BUCKET) == []


def test_batch_can_be_run_again_for_the_same_model(scoring_bucket, trained):
    _, run_id, _ = trained
    assert deploy(run_id, *BATCH) == 0
    assert deploy(run_id, *BATCH) == 0
    names = [job["TransformJobName"] for job in transform_jobs()]
    assert len(set(names)) == 2


def test_batch_without_waiting_keeps_the_model(scoring_bucket, trained, capsys):
    _, run_id, _ = trained
    assert deploy(run_id, *BATCH, "--no-wait") == 0
    assert "started." in capsys.readouterr().out
    assert len(transform_jobs()) == 1
    # Nothing waits for the job, so nothing can tidy up after it.
    assert len(boto3.client("sagemaker", region_name=REGION).list_models()["Models"]) == 1
    assert len(s3_keys(DEFAULT_BUCKET)) == 1


def test_batch_with_a_name_already_used(scoring_bucket, trained, capsys):
    _, run_id, _ = trained
    assert deploy(run_id, *BATCH, "--name", "nightly") == 0
    capsys.readouterr()
    assert deploy(run_id, *BATCH, "--name", "nightly") == 2
    error = capsys.readouterr().err
    assert "never reuses a job name" in error and "Traceback" not in error


# ------------------------------------------------ what a first run can hit ---


def test_serving_image_not_pushed_yet(aws, trained, capsys):
    _, run_id, _ = trained
    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE) == 2
    assert "mlflow sagemaker build-and-push-container" in capsys.readouterr().err


def test_no_execution_role_given(account, trained, capsys):
    """moto's caller is a plain user, not a role, so MLflow has no role to fall back on."""
    _, run_id, _ = trained
    assert deploy(run_id, "--mode", "realtime") == 2
    assert "--execution-role-arn" in capsys.readouterr().err


def test_anything_else_aws_refuses_is_one_line(account, trained, capsys):
    """Here a bucket that does not exist: the line names the call AWS refused, and why."""
    _, run_id, _ = trained
    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE,
                  "--bucket", "no-such-bucket") == 2
    error = capsys.readouterr().err
    assert "gradflo: AWS refused PutObject: The specified bucket does not exist" in error
    assert "Traceback" not in error


def test_no_credentials(monkeypatch, trained, capsys, tmp_path):
    uri, run_id, _ = trained
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                 "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
                 "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_ARN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))

    assert deploy(run_id, "--mode", "realtime", "--execution-role-arn", ROLE,
                  "--image-url", "example/image:1") == 2
    assert "No AWS credentials found" in capsys.readouterr().err
