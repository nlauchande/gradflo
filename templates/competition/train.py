"""Competition template: cross-validate, tune, and write a submission file.

Data: a small built-in competition (predict which customers leave), so this
runs offline with no account. For a real competition, download its data with
`data.py` and change the settings under "The competition" below.

    python train.py                          # gradient boosting, 5-fold CV
    python train.py --model logreg
    python train.py --set learning_rate=0.03 --set max_iter=400
    python train.py --tune 30                # 30 Optuna trials, then a final run
    python train.py --record-score RUN_ID 0.8731   # after you submit

Every run logs to MLflow: the score of each fold, their mean and spread, the
out-of-fold predictions, the submission file and the model. The submission
file is also written to `submissions/` at the top of the repo.
"""

from __future__ import annotations

import argparse
import ast
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from data import download

# MLflow warns that integer columns cannot hold missing values; the id and
# count columns here are never missing.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

EXPERIMENT = "gradflow-competition"
SUBMISSIONS_DIR = Path(__file__).resolve().parents[2] / "submissions"

# MLflow saves scikit-learn models in a format that only loads types it has
# been told are safe. These are the types the models below are made of, which
# is fine to allow for models you trained yourself.
TRUSTED_TYPES = [
    "numpy.dtype",
    "collections.OrderedDict",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMClassifier",
    "xgboost.core.Booster", "xgboost.sklearn.XGBClassifier",
    "catboost.core.CatBoostClassifier",
]

# --- The competition: change these for another one -------------------------
SOURCE = "sample"          # "sample", "kaggle" or "numerai"; see data.py
NAME = "churn"             # the competition's name at that source
ID_COLUMN = "customer_id"  # identifies a row in the submission file
TARGET = "churned"         # the column to predict (0 or 1)
# This template scores with ROC AUC and submits probabilities, which is what
# most yes/no competitions ask for. For another metric, change `score`.
METRIC = "auc"

# Starting parameters for each model. The last three need `uv sync --extra boost`.
DEFAULTS = {
    "logreg": {"alpha": 1.0},
    "hist": {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15},
    "lightgbm": {"learning_rate": 0.05, "n_estimators": 300, "num_leaves": 15},
    "xgboost": {"learning_rate": 0.05, "n_estimators": 300, "max_depth": 4},
    "catboost": {"learning_rate": 0.05, "iterations": 300, "depth": 4},
}

# What `tune` is allowed to try for each model.
SEARCH = {
    "logreg": lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True)},
    "hist": lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": t.suggest_int("max_iter", 100, 500, step=50),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 4, 48),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True),
    },
    "lightgbm": lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
        "num_leaves": t.suggest_int("num_leaves", 4, 48),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    },
    "xgboost": lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": t.suggest_int("max_depth", 2, 8),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    },
    "catboost": lambda t: {
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "iterations": t.suggest_int("iterations", 100, 600, step=50),
        "depth": t.suggest_int("depth", 2, 8),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1e-2, 10, log=True),
    },
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the training table (with the target) and the test table."""
    folder = download(SOURCE, NAME)
    return pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")


def score(y_true, predicted) -> float:
    """The competition's metric. Higher must be better."""
    return float(roc_auc_score(y_true, predicted))


def make_estimator(model: str, params: dict, seed: int):
    if model == "logreg":
        return LogisticRegression(**params, max_iter=1000)
    if model == "hist":
        return HistGradientBoostingClassifier(**params, random_state=seed)
    try:
        if model == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(**params, random_state=seed, verbose=-1)
        if model == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(**params, random_state=seed)
        if model == "catboost":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(**params, random_seed=seed, verbose=0,
                                      allow_writing_files=False)
    except ImportError as error:
        raise SystemExit(f"{model} is not installed. Run:  uv sync --extra boost") from error
    raise ValueError(f"Unknown model {model!r}; choose from {', '.join(DEFAULTS)}.")


def make_model(model: str, params: dict, X: pd.DataFrame, seed: int = 42):
    """Preprocessing plus the estimator, as one scikit-learn pipeline."""
    numeric = X.select_dtypes("number").columns.tolist()
    text = [column for column in X.columns if column not in numeric]
    if model == "logreg":  # needs complete, scaled numbers and one column per category
        prepare = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("text", OneHotEncoder(handle_unknown="ignore"), text),
        ])
    else:  # tree models cope with missing numbers; categories become codes
        prepare = ColumnTransformer([
            ("numeric", "passthrough", numeric),
            ("text", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                    encoded_missing_value=-1), text),
        ])
    return make_pipeline(prepare, make_estimator(model, params, seed))


def cross_validate(
    model: str = "hist",
    params: dict | None = None,
    *,
    folds: int = 5,
    seed: int = 42,
    run_name: str | None = None,
    nested: bool = False,
    submit: bool = True,
) -> str:
    """Score a model with cross-validation, log it to MLflow, return the run ID.

    With `submit`, the model is then refitted on all the training data, the
    submission file is written and both are logged. `tune` turns that off for
    its trials to keep them fast.
    """
    params = {**DEFAULTS[model], **(params or {})}
    train, test = load_data()
    X, y = train.drop(columns=[ID_COLUMN, TARGET]), train[TARGET]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or model, nested=nested) as run:
        mlflow.log_params({"model": model, "folds": folds, "seed": seed,
                           "competition": f"{SOURCE}/{NAME}", **params})

        # Each row is predicted by a model that never saw it ("out of fold").
        out_of_fold = np.zeros(len(X))
        fold_scores = []
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (fit_rows, held_out) in enumerate(splitter.split(X, y)):
            fold_model = make_model(model, params, X, seed).fit(X.iloc[fit_rows], y.iloc[fit_rows])
            out_of_fold[held_out] = fold_model.predict_proba(X.iloc[held_out])[:, 1]
            fold_scores.append(score(y.iloc[held_out], out_of_fold[held_out]))
            mlflow.log_metric(f"fold_{METRIC}", fold_scores[-1], step=fold)

        metrics = {f"cv_{METRIC}": float(np.mean(fold_scores)),
                   f"cv_{METRIC}_std": float(np.std(fold_scores))}
        mlflow.log_metrics(metrics)

        if submit:
            # Keep these: blending and stacking need them later.
            mlflow.log_text(
                pd.DataFrame({ID_COLUMN: train[ID_COLUMN], TARGET: out_of_fold})
                .to_csv(index=False), "out_of_fold.csv")

            final_model = make_model(model, params, X, seed).fit(X, y)
            submission = pd.DataFrame({
                ID_COLUMN: test[ID_COLUMN],
                TARGET: final_model.predict_proba(test.drop(columns=[ID_COLUMN]))[:, 1],
            })
            SUBMISSIONS_DIR.mkdir(exist_ok=True)
            path = SUBMISSIONS_DIR / f"{NAME}-{run.info.run_id[:8]}.csv"
            submission.to_csv(path, index=False)
            mlflow.log_artifact(str(path), "submission")
            mlflow.set_tag("submission", path.name)
            mlflow.sklearn.log_model(final_model, name="model", input_example=X.head(5),
                                     skops_trusted_types=TRUSTED_TYPES)

    print(f"{run_name or model}: cv_{METRIC}={metrics[f'cv_{METRIC}']:.4f} "
          f"(+/- {metrics[f'cv_{METRIC}_std']:.4f})"
          + (f", submission in {path}" if submit else ""))
    return run.info.run_id


def tune(model: str = "hist", trials: int = 20, *, folds: int = 5, seed: int = 42) -> str:
    """Search for better parameters with Optuna.

    Each trial is a child run scored by cross-validation. The best parameters
    then get a full run with a submission; its run ID is returned.
    """
    try:
        import optuna
    except ImportError as error:
        raise SystemExit("Optuna is not installed. Run:  uv sync --extra compete") from error
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial) -> float:
        run_id = cross_validate(model, SEARCH[model](trial), folds=folds, seed=seed,
                                run_name=f"trial {trial.number}", nested=True, submit=False)
        return mlflow.get_run(run_id).data.metrics[f"cv_{METRIC}"]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"tune {model}"):
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=trials)
        best_run_id = cross_validate(model, study.best_params, folds=folds, seed=seed,
                                     run_name=f"tuned {model}", nested=True)
        mlflow.log_params({"model": model, "trials": trials})
        mlflow.log_metric(f"best_cv_{METRIC}", study.best_value)
        mlflow.set_tag("best_run_id", best_run_id)
    return best_run_id


def record_score(run_id: str, leaderboard_score: float) -> None:
    """Note the score the competition gave a run's submission.

    Comparing it with the run's cross-validation score, over several
    submissions, tells you whether your validation can be trusted.
    """
    mlflow.MlflowClient().log_metric(run_id, f"leaderboard_{METRIC}", leaderboard_score)


def score_sample_submission(path: str | Path) -> float:
    """Sample competition only: score a submission like its leaderboard would."""
    solution = pd.read_csv(download("sample", "churn") / "solution.csv")
    both = solution.merge(pd.read_csv(path), on=ID_COLUMN, suffixes=("", "_predicted"))
    return score(both[TARGET], both[f"{TARGET}_predicted"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=list(DEFAULTS), default="hist")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="a model parameter, for example --set learning_rate=0.03")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", type=int, metavar="TRIALS",
                        help="search for better parameters with this many Optuna trials")
    parser.add_argument("--record-score", nargs=2, metavar=("RUN_ID", "SCORE"),
                        help="note the leaderboard score of a run's submission, then exit")
    args = parser.parse_args()

    if args.record_score:
        record_score(args.record_score[0], float(args.record_score[1]))
        return
    if args.tune:
        run_id = tune(args.model, args.tune, folds=args.folds, seed=args.seed)
    else:
        params = {}
        for setting in args.set:
            name, _, value = setting.partition("=")
            params[name] = ast.literal_eval(value)
        run_id = cross_validate(args.model, params, folds=args.folds, seed=args.seed)
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
