"""Classification template: predict a class.

Data: scikit-learn's breast cancer dataset (569 tumours, 30 measurements;
the target is malignant or benign). To use your own data, change `load_data`
and nothing else.

    python train.py                               # XGBoost, defaults
    python train.py --model logreg --alpha 0.5
    python train.py --sweep                       # small hyperparameter sweep
"""

from __future__ import annotations

import argparse
import warnings
from itertools import product

import mlflow
from matplotlib.figure import Figure
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# MLflow warns that integer columns cannot hold missing values. The only
# integers here are the predicted class labels, which are never missing.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

EXPERIMENT = "gradflow-classification"
CLASS_NAMES = ["malignant", "benign"]


def load_data(test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test."""
    data = load_breast_cancer(as_frame=True)
    return train_test_split(
        data.data, data.target, test_size=test_size, random_state=seed, stratify=data.target
    )


def confusion_matrix_figure(y_true, y_pred) -> Figure:
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=CLASS_NAMES, ax=ax, colorbar=False
    )
    ax.set_title("Confusion matrix (test set)")
    return fig


def train(
    model: str = "xgboost",
    *,
    alpha: float = 1.0,
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    test_size: float = 0.2,
    seed: int = 42,
    run_name: str | None = None,
    nested: bool = False,
) -> str:
    """Train one model, log it to MLflow and return the run ID."""
    X_train, X_test, y_train, y_test = load_data(test_size, seed)

    if model == "logreg":
        params = {"alpha": alpha}  # regularisation strength
        estimator = make_pipeline(StandardScaler(), LogisticRegression(**params, max_iter=1000))
    elif model == "xgboost":
        params = {"n_estimators": n_estimators, "max_depth": max_depth,
                  "learning_rate": learning_rate}
        estimator = XGBClassifier(**params, random_state=seed)
    else:
        raise ValueError(f"Unknown model {model!r}; choose 'logreg' or 'xgboost'.")

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or model, nested=nested) as run:
        mlflow.log_params({"model": model, "test_size": test_size, "seed": seed, **params})

        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        probabilities = estimator.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "f1": float(f1_score(y_test, predictions)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_figure(confusion_matrix_figure(y_test, predictions), "confusion_matrix.png")
        # XGBoost models are saved in XGBoost's own format, the rest as scikit-learn.
        flavor = mlflow.xgboost if model == "xgboost" else mlflow.sklearn
        flavor.log_model(estimator, name="model", input_example=X_train.head(5))

    print(f"{run_name or model}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return run.info.run_id


def sweep(
    max_depths: tuple[int, ...] = (2, 3, 4),
    learning_rates: tuple[float, ...] = (0.05, 0.1, 0.3),
    *,
    metric: str = "roc_auc",
    seed: int = 42,
) -> str:
    """Try every combination as a child run and return the best run's ID."""
    mlflow.set_experiment(EXPERIMENT)
    best_run_id, best_score = "", float("-inf")
    with mlflow.start_run(run_name="sweep") as parent:
        for max_depth, learning_rate in product(max_depths, learning_rates):
            run_id = train(
                "xgboost", max_depth=max_depth, learning_rate=learning_rate, seed=seed,
                run_name=f"depth={max_depth} lr={learning_rate}", nested=True,
            )
            score = mlflow.get_run(run_id).data.metrics[metric]
            if score > best_score:
                best_run_id, best_score = run_id, score
        mlflow.log_metric(f"best_{metric}", best_score)
        mlflow.set_tag("best_run_id", best_run_id)
    print(f"Best {metric}: {best_score:.3f} (run {best_run_id}, sweep {parent.info.run_id})")
    return best_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["logreg", "xgboost"], default="xgboost")
    parser.add_argument("--alpha", type=float, default=1.0, help="logreg only")
    parser.add_argument("--n-estimators", type=int, default=200, help="xgboost only")
    parser.add_argument("--max-depth", type=int, default=3, help="xgboost only")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="xgboost only")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep", action="store_true",
                        help="run a small XGBoost hyperparameter sweep instead")
    args = vars(parser.parse_args())
    run_id = sweep(seed=args["seed"]) if args.pop("sweep") else train(**args)
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
