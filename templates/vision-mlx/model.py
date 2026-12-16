"""The network, and how MLflow loads it.

MLflow has no built-in support for MLX, so this file is saved alongside the
trained weights ("models from code"). When the model is loaded, MLflow runs
this file to rebuild the network and fill in the weights.
"""

from __future__ import annotations

import mlflow
import mlx.core as mx
import mlx.nn as nn
import numpy as np

N_CLASSES = 10


class SmallCNN(nn.Module):
    """Two convolution blocks and a small classifier head."""

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.hidden = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.25)
        self.out = nn.Linear(128, n_classes)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.pool(nn.relu(self.conv1(x)))
        x = self.pool(nn.relu(self.conv2(x)))
        x = x.reshape(x.shape[0], -1)
        return self.out(self.dropout(nn.relu(self.hidden(x))))


class MLXImageClassifier(mlflow.pyfunc.PythonModel):
    """Takes images shaped (N, 28, 28, 1) and returns one score per class."""

    def load_context(self, context) -> None:
        self.model = SmallCNN()
        self.model.load_weights(context.artifacts["weights"])
        self.model.eval()

    def predict(self, context, model_input, params=None) -> np.ndarray:
        images = mx.array(np.asarray(model_input, dtype=np.float32))
        return np.array(self.model(images))


mlflow.models.set_model(MLXImageClassifier())
