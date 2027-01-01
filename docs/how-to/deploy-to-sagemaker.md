# Deploy to SageMaker

`gradflo deploy` can create a SageMaker endpoint, or a batch transform job, from a trained model.

> **How far this is tested.** gradflo's tests run these commands against an emulator of AWS, which accepts the requests and creates the resources but runs no containers. Predictions from a real AWS account have not been checked yet. Try it with something small first.

## Set up once

1. Install the AWS client:

    ```bash
    uv add 'gradflo[server]'
    ```

2. Have AWS credentials that work, from `aws configure`, environment variables or an IAM role.
3. Have a SageMaker execution role, and know its ARN.
4. Push MLflow's serving image to your account's registry. This needs Docker:

    ```bash
    uv run mlflow sagemaker build-and-push-container
    ```

Keep `uv run gradflo start` running, so the model can be read from MLflow. If it is not on port 5001, add `--tracking-uri`.

## Create an endpoint

See what would be created first:

```bash
uv run gradflo deploy <run-id> --mode realtime --target sagemaker \
  --region eu-west-1 --execution-role-arn arn:aws:iam::<account>:role/<role> --dry-run
```

Run it again without `--dry-run` to create it. gradflo waits until the endpoint is in service. The endpoint is called `gradflo-realtime-` and the first eight characters of the run ID, unless you pass `--name`.

**An endpoint costs money until you delete it, and gradflo does not delete it for you:**

```bash
aws sagemaker delete-endpoint --endpoint-name <name> --region eu-west-1
```

Deploying the same run again is refused while its endpoint exists. Delete it first, or pass another `--name`.

## Score files in S3

```bash
uv run gradflo deploy <run-id> --mode batch --target sagemaker \
  --input s3://my-bucket/in/ --output s3://my-bucket/out/ \
  --region eu-west-1 --execution-role-arn arn:aws:iam::<account>:role/<role>
```

`--input` and `--output` are both folders in S3. The files are read as CSV unless you pass `--content-type`. Each job gets a name of its own, and gradflo removes its temporary model and files when the job ends.

## Choose the machines

`--instance-type` (default `ml.m5.large`) and `--instance-count` (default 1). With `--no-wait` the command returns at once, and the files it uploaded are kept.

Every option is in the [command reference](../reference/commands.md#gradflo-deploy).
