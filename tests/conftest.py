"""Shared test fixtures."""

from __future__ import annotations

import mlflow
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A small model logged to a throwaway MLflow store: (tracking_uri, run_id, X)."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("gradflo-test", artifact_location=(root / "artifacts").as_uri())
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    with mlflow.start_run(experiment_id=exp) as run:
        mlflow.sklearn.log_model(Ridge().fit(X, y), name="model", input_example=X.head(3))
    return uri, run.info.run_id, X
