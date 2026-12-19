"""The gradflo command line.

    gradflo deploy <run> --mode realtime                     serve on 127.0.0.1
    gradflo deploy <run> --mode batch --input data.csv       predict a file
    gradflo deploy <run> --mode realtime --target sagemaker  a SageMaker endpoint
    gradflo deploy <run> --mode batch --target sagemaker \\
        --input s3://bucket/in/ --output s3://bucket/out/    a batch transform job

<run> is an MLflow run ID or any model URI (runs:/..., models:/..., a path).
Add --dry-run to print what would happen without doing it.
"""

from __future__ import annotations

import argparse
import os
import sys

from gradflo import __version__
from gradflo import deploy as d

DEFAULT_TRACKING_URI = f"http://127.0.0.1:{os.environ.get('MLFLOW_PORT', '5001')}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gradflo", description="Take a model from an MLflow run to a deployment.")
    parser.add_argument("--version", action="version", version=f"gradflo {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "deploy", help="deploy a model for real-time or batch predictions",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="MLflow run ID, or a model URI such as models:/name/1")
    p.add_argument("--mode", required=True, choices=d.MODES)
    p.add_argument("--target", default="local", choices=d.TARGETS,
                   help="where to deploy (default: local)")
    p.add_argument("--name", help="endpoint or job name (default: derived from the run)")
    p.add_argument("--artifact-path", default="model",
                   help="model folder inside the run (default: model)")
    p.add_argument("--tracking-uri",
                   help="MLflow server (default: $MLFLOW_TRACKING_URI, else the local "
                        "gradflow server on 127.0.0.1:$MLFLOW_PORT or 5001)")
    p.add_argument("--dry-run", action="store_true",
                   help="print what would be deployed and stop")

    g = p.add_argument_group("batch")
    g.add_argument("--input", help="file to score locally, or an s3:// prefix on SageMaker")
    g.add_argument("--output", help="CSV file locally, or an s3:// prefix on SageMaker "
                                    "(local default: <input>.predictions.csv)")
    g.add_argument("--content-type", default="text/csv",
                   help="SageMaker input content type (default: text/csv)")

    g = p.add_argument_group("local real time")
    g.add_argument("--port", type=int, default=5050, help="default: 5050")
    g.add_argument("--host", default="127.0.0.1", help="default: 127.0.0.1")

    g = p.add_argument_group("sagemaker")
    g.add_argument("--region", default=os.environ.get("AWS_DEFAULT_REGION", d.DEFAULT_REGION))
    g.add_argument("--instance-type", default=d.DEFAULT_INSTANCE_TYPE)
    g.add_argument("--instance-count", type=int, default=1)
    g.add_argument("--execution-role-arn")
    g.add_argument("--image-url", help="ECR image from `mlflow sagemaker build-and-push-container`")
    g.add_argument("--bucket", help="S3 bucket for the model artifacts")
    g.add_argument("--no-wait", dest="wait", action="store_false",
                   help="return once SageMaker has accepted the request; the uploaded "
                        "model files are then kept, not tidied up")
    return parser


def spec_from_args(args: argparse.Namespace) -> d.DeploySpec:
    return d.DeploySpec(
        run=args.run, mode=args.mode, target=args.target, name=args.name,
        artifact_path=args.artifact_path, input=args.input, output=args.output,
        content_type=args.content_type, host=args.host, port=args.port,
        region=args.region, instance_type=args.instance_type,
        instance_count=args.instance_count, execution_role_arn=args.execution_role_arn,
        image_url=args.image_url, bucket=args.bucket, wait=args.wait,
    )


def cmd_deploy(args: argparse.Namespace) -> int:
    spec = spec_from_args(args)
    d.validate(spec)
    if args.dry_run:
        print(d.describe(spec))
        return 0

    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri  # also for `mlflow models serve`
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)

    if spec.target == "local" and spec.mode == "batch":
        out = d.predict_batch_local(spec)
        print(f"Wrote predictions to {out}")
    elif spec.target == "local":
        proc = d.start_local_server(spec)
        url = f"http://{spec.host}:{spec.port}/invocations"
        print(f"\nServing {spec.model_uri}\n\n  {url}\n\n"
              "Try it:\n"
              f"  curl {url} -H 'Content-Type: application/json' \\\n"
              "    -d '{\"dataframe_split\": {\"columns\": [...], \"data\": [[...]]}}'\n\n"
              "Press Ctrl-C to stop.", flush=True)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            return 0
        finally:
            d.stop_local_server(proc)
    elif spec.mode == "realtime":
        d.deploy_sagemaker_realtime(spec)
        print(f"SageMaker endpoint {spec.deployment_name} in {spec.region}"
              + (" is in service." if spec.wait else " is being created."))
    else:
        d.deploy_sagemaker_batch(spec)
        print(f"SageMaker transform job {spec.deployment_name} "
              + (f"finished. Output is in {spec.output}" if spec.wait else "started."))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_deploy(args)
    except d.DeployError as exc:
        print(f"gradflo: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
