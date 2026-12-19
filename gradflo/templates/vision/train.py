"""Computer vision template: classify images with a small CNN.

Data: FashionMNIST (70,000 greyscale 28x28 pictures of clothing, 10 classes),
downloaded on first use to `data/` next to this file (about 30 MB). To
use your own images, change `load_data`, `CLASS_NAMES` and the first layer of
`SmallCNN`.

Needs PyTorch, which a project created from this template already has.

    python train.py
    python train.py --epochs 5 --lr 0.0005
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

EXPERIMENT = "gradflo-vision"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DATA_DIR = Path(__file__).resolve().parent / "data"
# `gradflo check` sets this to keep the smoke test short.
QUICK = bool(os.environ.get("GRADFLO_QUICK"))


def pick_device() -> torch.device:
    """Use an NVIDIA GPU or an Apple GPU when there is one, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data(batch_size: int = 128, limit: int | None = None):
    """Return (train_loader, test_loader). `limit` caps the training set size."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),  # FashionMNIST mean and std
    ])
    train_set = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=transform)
    if limit:
        train_set = Subset(train_set, range(min(limit, len(train_set))))
        test_set = Subset(test_set, range(min(max(limit // 4, 1), len(test_set))))
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(test_set, batch_size=512))


class SmallCNN(nn.Module):
    """Two convolution blocks and a small classifier head."""

    def __init__(self, n_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (mean loss, accuracy) over a data loader."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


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
    torch.manual_seed(seed)
    device = pick_device()
    train_loader, test_loader = load_data(batch_size, limit)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or f"cnn {epochs} epochs") as run:
        mlflow.log_params({
            "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
            "device": device.type, "train_images": len(train_loader.dataset),
        })

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss, seen = 0.0, 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(images), labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(labels)
                seen += len(labels)

            val_loss, val_accuracy = evaluate(model, test_loader, device)
            mlflow.log_metrics(
                {"train_loss": running_loss / seen, "val_loss": val_loss,
                 "val_accuracy": val_accuracy},
                step=epoch,
            )
            print(f"epoch {epoch}/{epochs} on {device.type}: "
                  f"train_loss={running_loss / seen:.3f} val_accuracy={val_accuracy:.3f}")

        mlflow.log_metric("accuracy", val_accuracy)
        example = next(iter(test_loader))[0][:4].numpy()
        mlflow.pytorch.log_model(model.cpu().eval(), name="model", input_example=example)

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
