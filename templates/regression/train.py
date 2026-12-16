"""Regression template: predict a number.

Data: scikit-learn's diabetes dataset (442 patients, 10 features; the target
is disease progression one year later). To use your own data, change
`load_data` and nothing else.

    python train.py                                   # gradient boosting, defaults
    python train.py --model ridge --alpha 0.5
    python train.py --n-estimators 500 --max-depth 4
"""

from __future__ import annotations

import argparse

import mlflow
import numpy as np
from matplotlib.figure import Figure
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXPERIMENT = "gradflow-regression"
# MLflow saves scikit-learn models in a format that only loads types it has
# been told are safe. Tree-based models need this one allowed explicitly,
# which is fine for models you trained yourself.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def load_data(test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test."""
    data = load_diabetes(as_frame=True)
    return train_test_split(data.data, data.target, test_size=test_size, random_state=seed)


def predicted_vs_actual(y_true, y_pred) -> Figure:
    fig = Figure(figsize=(5, 5))
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, alpha=0.6)
    low, high = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], linestyle="--", color="grey")
    ax.set(xlabel="Actual", ylabel="Predicted", title="Predicted vs actual (test set)")
    return fig


def train(
    model: str = "boosting",
    *,
    alpha: float = 1.0,
    n_estimators: int = 300,
    max_depth: int = 3,
    learning_rate: float = 0.05,
    test_size: float = 0.2,
    seed: int = 42,
    run_name: str | None = None,
) -> str:
    """Train one model, log it to MLflow and return the run ID."""
    X_train, X_test, y_train, y_test = load_data(test_size, seed)

    if model == "ridge":
        params = {"alpha": alpha}
        estimator = make_pipeline(StandardScaler(), Ridge(**params))
    elif model == "boosting":
        params = {"n_estimators": n_estimators, "max_depth": max_depth,
                  "learning_rate": learning_rate}
        estimator = GradientBoostingRegressor(**params, random_state=seed)
    else:
        raise ValueError(f"Unknown model {model!r}; choose 'ridge' or 'boosting'.")

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or model) as run:
        mlflow.log_params({"model": model, "test_size": test_size, "seed": seed, **params})

        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions)),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_figure(predicted_vs_actual(y_test, predictions), "predicted_vs_actual.png")
        mlflow.sklearn.log_model(estimator, name="model", input_example=X_train.head(5),
                                 skops_trusted_types=TRUSTED_TYPES)

    print(f"{model}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["ridge", "boosting"], default="boosting")
    parser.add_argument("--alpha", type=float, default=1.0, help="ridge only")
    parser.add_argument("--n-estimators", type=int, default=300, help="boosting only")
    parser.add_argument("--max-depth", type=int, default=3, help="boosting only")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="boosting only")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_id = train(**vars(args))
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
