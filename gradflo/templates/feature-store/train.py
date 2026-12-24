"""Feature store template: train on approved features, by name.

Data: 101,140 flights out of New York's LaGuardia airport in 2013. The question,
two hours before departure: will this flight land 30 minutes late or more? What
was known by then (delays at the airport, how the plane landed last time, the
weather) comes from the feature list in `features/`, joined by date.

    python train.py                   # flight details and the approved features
    python train.py --no-features     # flight details only, to compare
    python train.py --max-iter 200

The data is the public domain nycflights13 package. It has no landing times, so
`landed_at` in `tables/arrivals.parquet` is estimated: take-off, plus time in the
air, plus 30 minutes. It only holds the planes' flights out of LaGuardia.
"""

from __future__ import annotations

import argparse
import warnings

import mlflow
import pandas as pd
from matplotlib.figure import Figure
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import RocCurveDisplay, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from gradflo.features import load

# MLflow warns that integer columns cannot hold missing values. The integers
# here come from the timetable, which has none.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

EXPERIMENT = "gradflo-feature-store"
# MLflow saves scikit-learn models in a format that only loads types it has
# been told are safe. This kind of model needs these three allowed explicitly,
# which is fine for models you trained yourself.
TRUSTED_TYPES = [
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
]
FEATURE_LIST = "flight_delay_v1"
TARGET = "late"
TIME = "predict_at"
CATEGORIES = ["carrier", "dest"]
DETAILS = [*CATEGORIES, "distance", "sched_hour", "weekday"]
TEST_FROM = "2013-11-01"


def load_data() -> tuple[pd.DataFrame, list[str]]:
    """The training table, and the names of the columns that came from the store."""
    details = pd.read_parquet("tables/flights.parquet")
    table = load(FEATURE_LIST)
    return table, [c for c in table.columns if c not in details.columns]


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn from the past, test on the future. Never shuffle rows that have a date:
    the model would learn from the days it is tested on."""
    before = table[TIME] < TEST_FROM
    return table[before], table[~before]


def roc_figure(y_true, scores) -> Figure:
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    RocCurveDisplay.from_predictions(y_true, scores, ax=ax, plot_chance_level=True)
    ax.set_title("Late flights (test months)")
    return fig


def train(features: bool = True, *, max_iter: int = 100, learning_rate: float = 0.1,
          seed: int = 42, run_name: str | None = None) -> str:
    """Train one model, log it to MLflow and return the run ID."""
    run_name = run_name or ("with features" if features else "flight details only")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        if features:
            table, from_store = load_data()  # inside the run, which records what was used
        else:
            table, from_store = pd.read_parquet("tables/flights.parquet"), []
        columns = DETAILS + from_store
        train_rows, test_rows = split(table)
        params = {"max_iter": max_iter, "learning_rate": learning_rate}
        mlflow.log_params({"test_from": TEST_FROM, "seed": seed, **params})

        encode = make_column_transformer(
            (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=float("nan")),
             CATEGORIES), remainder="passthrough")
        model = make_pipeline(encode, HistGradientBoostingClassifier(
            **params, categorical_features=list(range(len(CATEGORIES))), early_stopping=False,
            random_state=seed))
        model.fit(train_rows[columns], train_rows[TARGET])
        scores = model.predict_proba(test_rows[columns])[:, 1]

        metrics = {
            "roc_auc": float(roc_auc_score(test_rows[TARGET], scores)),
            "average_precision": float(average_precision_score(test_rows[TARGET], scores)),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_figure(roc_figure(test_rows[TARGET], scores), "roc_curve.png")
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=TRUSTED_TYPES,
                                 input_example=train_rows[columns].head(5))

    print(f"{run_name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-features", dest="features", action="store_false",
                        help="train on the flight details only, to compare")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    print(f"MLflow run: {train(**vars(parser.parse_args()))}")


if __name__ == "__main__":
    main()
