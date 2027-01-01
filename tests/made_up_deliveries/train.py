"""Made-up delivery times, to test the model tools on units and categories.

Data: 800 invented deliveries, drawn from a formula with random noise. The
outcome is the minutes one delivery took.

    python train.py
"""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
SPEED = {"bike": 15.0, "van": 30.0, "truck": 24.0}  # km per hour


def load_data(test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test."""
    rng, n = np.random.default_rng(7), 800
    vehicle = rng.choice(list(SPEED), n, p=[0.35, 0.45, 0.2])
    X = pd.DataFrame({
        "distance": np.round(np.where(vehicle == "bike", rng.uniform(0.5, 9, n),
                                      rng.uniform(1, 38, n)), 1),
        "weight": np.round(np.where(vehicle == "truck", rng.uniform(5, 30, n),
                                    rng.uniform(0.2, 12, n)), 1),
        "stops": rng.integers(0, 9, n),
        "vehicle": vehicle,
        "rush_hour": rng.random(n) < 0.3,
    })
    speed = X["vehicle"].map(SPEED).astype(float)
    minutes = (X["distance"] / speed * 60 * np.where(X["rush_hour"], 1.4, 1.0)
               + 4 * X["stops"] + 0.4 * X["weight"] + 5)
    y = pd.Series(np.round(minutes * rng.normal(1, 0.1, n), 1), name="minutes")
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def train(test_size: float = 0.2, seed: int = 42) -> str:
    """Train one model, log it to MLflow and return the run ID."""
    X_train, X_test, y_train, y_test = load_data(test_size, seed)
    # Ignoring unknown categories is common practice, and it is why a bare
    # endpoint answers for a vehicle that does not exist.
    encode = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["vehicle"]),
                                     remainder="passthrough")
    model = make_pipeline(encode, GradientBoostingRegressor(random_state=seed))
    mlflow.set_experiment("made-up-deliveries")
    with mlflow.start_run(run_name="boosting") as run:
        mlflow.log_params({"test_size": test_size, "seed": seed})
        predictions = model.fit(X_train, y_train).predict(X_test)
        mlflow.log_metrics({"mae": float(mean_absolute_error(y_test, predictions)),
                            "r2": float(r2_score(y_test, predictions))})
        mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(5),
                                 skops_trusted_types=TRUSTED_TYPES)
    return run.info.run_id


if __name__ == "__main__":
    print(f"MLflow run: {train()}")
