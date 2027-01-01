# Train on another machine

Your training script is an ordinary Python file, and `uv.lock` pins every library. So the same script runs on a bigger machine with the same versions.

You need an MLflow server that the other machine can reach, or the results stay on that machine. See [Log to a shared MLflow server](share-mlflow.md).

## On a server

On your laptop, commit `uv.lock` and push the project to your own git remote.

On the server, [install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/<you>/my-project
cd my-project
MLFLOW_TRACKING_URI=https://mlflow.example.com uv run python train.py
```

Your `data/` folder is not in git. Copy it over separately, or have `load_data` read from somewhere both machines can reach.

## As a container

Job runners, Kubernetes and the like take a container image. Your project has a `Dockerfile` that makes one:

```bash
docker build -t my-project .
```

```bash
docker run --rm -e MLFLOW_TRACKING_URI=https://mlflow.example.com my-project
```

The image runs the project's script once and exits. To pass options, give the whole command:

```bash
docker run --rm -e MLFLOW_TRACKING_URI=https://mlflow.example.com my-project \
  python train.py --max-depth 2
```

`uv.lock` has to exist before you build. Any `uv run` command creates it. `data/` is left out of the image, so mount it when the script needs it: `-v "$PWD/data:/workspace/data"`.
