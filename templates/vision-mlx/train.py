"""Computer vision template in MLX: classify images with a small CNN.

The same task as the `vision` template, written with MLX, Apple's machine
learning framework. On an Apple Silicon Mac it trains on the GPU; on Linux it
runs on the CPU. The network itself is defined in `model.py`.

Data: FashionMNIST (70,000 greyscale 28x28 pictures of clothing, 10 classes),
downloaded on first use to `data/` at the top of the repo (about 30 MB).

Needs the mlx extra:  uv sync --extra mlx

    python train.py
    python train.py --epochs 5 --lr 0.0005
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import mlflow
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from model import SmallCNN

EXPERIMENT = "gradflow-vision-mlx"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
# The same folder the PyTorch template downloads to, so the files are shared.
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "FashionMNIST" / "raw"
MIRROR = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
FILES = {  # file name -> MD5 checksum
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
# `uv run start.py check` sets this to keep the smoke test short.
QUICK = bool(os.environ.get("GRADFLOW_QUICK"))


def _fetch(name: str) -> Path:
    """Download one dataset file if it is not there yet, and verify it."""
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(MIRROR + name, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != FILES[name]:
        path.unlink()
        raise RuntimeError(f"{name} is corrupt and was removed. Run again to download it.")
    return path


def _read(name: str, header_bytes: int) -> np.ndarray:
    with gzip.open(_fetch(name)) as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=header_bytes)


def load_data(limit: int | None = None):
    """Return x_train, y_train, x_test, y_test as NumPy arrays.

    Images have shape (N, 28, 28, 1): MLX puts the channel last. `limit` caps
    the training set size.
    """
    def images(name: str) -> np.ndarray:
        pixels = _read(name, 16).reshape(-1, 28, 28, 1).astype(np.float32) / 255
        return (pixels - 0.2860) / 0.3530  # FashionMNIST mean and std

    x_train, y_train = images("train-images-idx3-ubyte.gz"), _read("train-labels-idx1-ubyte.gz", 8)
    x_test, y_test = images("t10k-images-idx3-ubyte.gz"), _read("t10k-labels-idx1-ubyte.gz", 8)
    if limit:
        test_limit = max(limit // 4, 1)
        x_train, y_train = x_train[:limit], y_train[:limit]
        x_test, y_test = x_test[:test_limit], y_test[:test_limit]
    return x_train, y_train.astype(np.int32), x_test, y_test.astype(np.int32)


def loss_fn(model: nn.Module, images: mx.array, labels: mx.array) -> mx.array:
    return nn.losses.cross_entropy(model(images), labels, reduction="mean")


def evaluate(model: nn.Module, images: np.ndarray, labels: np.ndarray,
             batch_size: int = 512) -> tuple[float, float]:
    """Return (mean loss, accuracy)."""
    model.eval()
    total_loss, correct = 0.0, 0
    for start in range(0, len(images), batch_size):
        x = mx.array(images[start:start + batch_size])
        y = mx.array(labels[start:start + batch_size])
        logits = model(x)
        total_loss += nn.losses.cross_entropy(logits, y, reduction="sum").item()
        correct += (mx.argmax(logits, axis=1) == y).sum().item()
    return total_loss / len(images), correct / len(images)


def train(
    *,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    limit: int | None = None,
    seed: int = 42,
    run_name: str | None = None,
) -> str:
    """Train the CNN, log it to MLflow and return the run ID."""
    if QUICK:
        epochs, limit = 1, 2000
    mx.random.seed(seed)
    shuffle = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test = load_data(limit)

    model = SmallCNN()
    mx.eval(model.parameters())
    optimizer = optim.Adam(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    device = str(mx.default_device())

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or f"mlx cnn {epochs} epochs") as run:
        mlflow.log_params({
            "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
            "device": device, "train_images": len(x_train),
        })

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            order = shuffle.permutation(len(x_train))
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                loss, grads = loss_and_grad(model, mx.array(x_train[batch]),
                                            mx.array(y_train[batch]))
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)  # MLX is lazy: compute now
                running_loss += loss.item() * len(batch)

            train_loss = running_loss / len(x_train)
            val_loss, val_accuracy = evaluate(model, x_test, y_test)
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_accuracy},
                step=epoch,
            )
            print(f"epoch {epoch}/{epochs} on {device}: "
                  f"train_loss={train_loss:.3f} val_accuracy={val_accuracy:.3f}")

        mlflow.log_metric("accuracy", val_accuracy)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.safetensors"
            model.save_weights(str(weights))
            mlflow.pyfunc.log_model(
                name="model",
                python_model=str(Path(__file__).with_name("model.py")),  # see model.py
                artifacts={"weights": str(weights)},
                input_example=x_test[:4],
            )

    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None,
                        help="train on only this many images (for quick experiments)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_id = train(**vars(args))
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
