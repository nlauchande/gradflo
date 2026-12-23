"""Serve one trained model as tools an agent can call, over MCP on stdio.

    python -m gradflo.tools_server <model>            serve (an agent client starts this)
    python -m gradflo.tools_server <model> --show     print what the agent will see
    python -m gradflo.tools_server <model> --config   print the client configuration

<model> is an MLflow run ID, models:/name/version or models:/name@alias, in the
tracking store of the project you are in (or the one given with --project).

A bare predict endpoint answers any row of numbers. These tools refuse a call
they cannot read safely, warn when an input is unlike the training data, and
only give an uncertainty range that was calibrated on held-out rows. What the
model has seen comes from `load_data` in the project's train.py, and is used
only if it reproduces the metrics the run logged.

Two things run code. Loading a model file can, so models are loaded only from
the project's own tracking store. Reading the training data runs the project's
own train.py, as training did. The tools themselves are read-only: none can
train, delete, register or deploy. Every call is written to
`.gradflo/tool_calls.jsonl` in the project, inputs included.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import tempfile
import tomllib
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

# The server talks to the project's store and nothing else.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from gradflo import __version__, local  # noqa: E402

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LEVEL = 0.9  # the share of cases an uncertainty range is meant to cover
MAX_CATEGORIES = 100
# An input is called out of step with the others when it is this many times
# further from what they suggest than any training row was. Chosen by
# cross-validation on the training rows of the two bundled datasets.
JOINT_MARGIN = 1.25

KINDS = {"double": "number", "float": "number", "long": "integer", "integer": "integer",
         "boolean": "boolean", "string": "string"}
DTYPES = {"double": "float64", "float": "float32", "long": "int64", "integer": "int32",
          "boolean": "bool", "string": "object"}
SETTINGS = "model_tool.toml"
METHOD = ("One at a time swap with a typical value: each input in turn is replaced by its "
          "typical training value (the median, or the most common one) while the others stay "
          "as given, and the change in the prediction is recorded.")
METHOD_LIMITS = ("This describes the model, not the world: it does not show what causes the "
                 "outcome. The changes need not add up, and when inputs move together the "
                 "credit between them is not reliable.")


class ToolError(Exception):
    """A problem the project's owner can fix; shown as one line."""


# --------------------------------------------------- finding the model ---


@dataclass
class Found:
    """A model in the project's tracking store, copied or mapped to a local folder."""
    folder: Path
    run: Any
    model_id: str
    name: str
    version: str | None
    store: str


def open_store(root: Path) -> tuple[mlflow.MlflowClient, Path | None, str]:
    """The project's tracking store, read-only when it is the local one.

    Returns the client, the local artifacts folder (None for a remote store)
    and a description. `gradflo start` does not need to be running.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        artifacts, where = None, "MLFLOW_TRACKING_URI"
    else:
        db = root / ".gradflo" / "mlflow.db"
        if not db.is_file():
            raise ToolError(f"No tracking store in {root}: {db} does not exist. Train a model "
                            "first, or give the project's folder with --project.")
        # mode=ro makes SQLite itself refuse any write. The driver is named because MLflow
        # takes a bare sqlite:/// address for a path and makes a folder for it.
        uri = f"sqlite+pysqlite:///{db.resolve().as_uri()}?mode=ro&uri=true"
        artifacts, where = (root / ".gradflo" / "artifacts").resolve(), str(db)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri), artifacts, where


def find_model(model: str, root: Path) -> Found:
    """Resolve `model` in the project's store. Paths and other URIs are refused."""
    registered = re.fullmatch(r"models:/([^/@]+)(?:/(\d+)|@([^/@]+))", model)
    if not registered and not re.fullmatch(r"[0-9a-f]{32}", model):
        raise ToolError(
            f"{model!r} is not a run ID, models:/name/version or models:/name@alias. A model file "
            "can run code when it is loaded, so only models in the project's own tracking store "
            "are served, never a path or a URL.")
    client, artifacts, where = open_store(root)
    try:
        version = None
        if registered:
            name, number, alias = registered.groups()
            entry = (client.get_model_version(name, number) if number
                     else client.get_model_version_by_alias(name, alias))
            version, run_id, model_id = str(entry.version), entry.run_id, entry.model_id
            # A registry entry may point anywhere. Follow it only into this store.
            if not run_id:
                raise ToolError(f"{model} was not registered from a run in this project's store.")
        else:
            run_id, model_id = model, None
        run = client.get_run(run_id)
        logged = [o.model_id for o in (run.outputs.model_outputs if run.outputs else [])]
        if model_id is None and len(logged) == 1:
            model_id = logged[0]
        if model_id not in logged:
            raise ToolError(f"Run {run_id} logged {len(logged)} models, and {model} does not say "
                            "which one is meant." if logged else f"Run {run_id} logged no model.")
        info = client.get_logged_model(model_id)
        experiment = client.get_experiment(run.info.experiment_id)
    except MlflowException as exc:
        raise ToolError(f"{model} was not found in {where}: {str(exc).splitlines()[0]}") from None

    location = info.artifact_location
    home = experiment.artifact_location.rstrip("/") + "/"
    if not location.startswith(home) or ".." in re.split(r"[\\/]", unquote(location)):
        raise ToolError(f"The files of {model} are outside this project's tracking store "
                        f"({location}), so they are not loaded.")
    if registered and entry.source not in (location, f"models:/{model_id}",
                                           f"runs:/{run_id}/{info.name}"):
        raise ToolError(f"{model} points at {entry.source}, not at the files its run logged, "
                        "so it is not loaded.")
    if artifacts is not None and location.startswith("mlflow-artifacts:"):
        folder = (artifacts / unquote(urlparse(location).path).lstrip("/")).resolve()
        if not folder.is_relative_to(artifacts) or not folder.is_dir():
            raise ToolError(f"The files of {model} are not in {artifacts}.")
    else:
        path = (url2pathname(urlparse(location).path) if location.startswith("file:")
                else location)
        if artifacts is not None and ("://" not in path) and \
                not Path(path).resolve().is_relative_to(root.resolve()):
            raise ToolError(f"The files of {model} are outside this project ({location}), so they "
                            "are not loaded.")
        try:
            folder = Path(mlflow.artifacts.download_artifacts(
                artifact_uri=location, dst_path=tempfile.mkdtemp(prefix="gradflo-tool-")
                if "://" in location and not location.startswith("file:") else None))
        except (MlflowException, OSError) as exc:
            raise ToolError(f"The files of {model} could not be read: {exc}") from None
    label = name if registered else f"{experiment.name}/{run.info.run_name}"
    return Found(folder, run, model_id, label, version, where)


# ----------------------------------------------- what the model has seen ---


@dataclass
class Reference:
    """The rows the run was trained and tested on, or why they are not known."""
    X_train: pd.DataFrame | None = None
    X_test: pd.DataFrame | None = None
    y_test: np.ndarray | None = None
    unseen: np.ndarray | None = None  # which test rows are not also training rows
    target: str | None = None
    class_names: dict[Any, str] | None = None
    about: str | None = None
    problem: str | None = None
    checked: list[str] = field(default_factory=list)


def about_the_data(doc: str | None) -> str | None:
    """The "Data: ..." paragraph of a train.py docstring, without its how-to."""
    for paragraph in re.split(r"\n\s*\n", doc or ""):
        text = " ".join(paragraph.split())
        if text.startswith("Data:"):
            return re.sub(r"\s*To use your own data.*$", "", text)
    return None


def not_in(train: tuple[pd.DataFrame, Any], test: tuple[pd.DataFrame, Any]) -> np.ndarray:
    """Which test rows, answer included, are not also in the training rows."""
    def keys(X: pd.DataFrame, y: Any) -> pd.Series:
        table = X.reset_index(drop=True).assign(**{"the answer": np.asarray(y)})
        return pd.util.hash_pandas_object(table.astype({
            c: str for c in table if table[c].dtype == object}), index=False)
    return ~keys(*test).isin(keys(*train)).to_numpy()


def load_reference(script: Path, run: Any, columns: list[str]) -> Reference:
    """Call `load_data` in the project's train.py with the settings the run logged."""
    if not script.is_file():
        return Reference(problem=f"there is no {script.name} to read the training data with")
    spec = importlib.util.spec_from_file_location("gradflo_project_train", script)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(script.parent))
    bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave no files behind
    try:
        spec.loader.exec_module(module)
        load = module.load_data
        kwargs = {}
        for name, p in inspect.signature(load).parameters.items():
            if name in run.data.params and type(p.default) in (int, float, str):
                kwargs[name] = type(p.default)(run.data.params[name])
        X_train, X_test, y_train, y_test = load(**kwargs)
        if list(X_train.columns) != columns or list(X_test.columns) != columns:
            raise ValueError("its columns are not the model's inputs")
        unseen = not_in((X_train, y_train), (X_test, y_test))
    except Exception as exc:  # the project's own code: anything can go wrong in it
        traceback.print_exc()
        return Reference(problem=f"load_data in {script.name} could not be used "
                                 f"({type(exc).__name__}: {exc})")
    finally:
        sys.path.remove(str(script.parent))
        sys.dont_write_bytecode = bytecode
    names = getattr(module, "CLASS_NAMES", None)
    # A list names classes 0, 1, 2 and so on; a dict says itself which class each name is for.
    names = (dict(enumerate(names)) if isinstance(names, (list, tuple)) else
             names if isinstance(names, dict) else {})
    return Reference(X_train.reset_index(drop=True), X_test.reset_index(drop=True),
                     np.asarray(y_test), unseen, getattr(y_train, "name", None),
                     {k: str(v) for k, v in names.items()} or None, about_the_data(module.__doc__))


def recompute(name: str, y: np.ndarray, predicted: np.ndarray, proba: np.ndarray | None):
    from sklearn import metrics as m
    return {
        "rmse": lambda: math.sqrt(m.mean_squared_error(y, predicted)),
        "mae": lambda: m.mean_absolute_error(y, predicted),
        "r2": lambda: m.r2_score(y, predicted),
        "accuracy": lambda: m.accuracy_score(y, predicted),
        "f1": lambda: m.f1_score(y, predicted),
        "roc_auc": lambda: m.roc_auc_score(y, proba[:, 1]),
    }[name]()


def confirm(reference: Reference, logged: dict[str, float], predicted: np.ndarray,
            proba: np.ndarray | None) -> None:
    """Keep the data only if it gives the metrics the run logged when it was trained."""
    for name in ("rmse", "mae", "r2", "accuracy", "f1", "roc_auc"):
        if name not in logged:
            continue
        try:
            now = float(recompute(name, reference.y_test, predicted, proba))
        except (ValueError, TypeError, IndexError):
            continue
        if not math.isclose(now, logged[name], rel_tol=1e-6, abs_tol=1e-9):
            reference.problem = (f"load_data no longer gives the data this run used: {name} on "
                                 f"its test rows is {now:.4g} and the run logged {logged[name]:.4g}")
            return
        reference.checked.append(name)
    if not reference.checked:
        reference.problem = ("the run logged no metric that could confirm load_data still gives "
                             "the data it was trained on")


# ------------------------------------------------------------ uncertainty ---


def conformal_quantile(scores: np.ndarray, level: float = LEVEL) -> float | None:
    """The split conformal cut-off, or None when there are too few rows for the level."""
    rank = math.ceil((len(scores) + 1) * level)
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else None


def halves_coverage(scores: np.ndarray, lowest: np.ndarray, splits: int = 500,
                    level: float = LEVEL) -> float | None:
    """Coverage measured by calibrating on a random half and counting on the other half.

    `lowest` is each row's smallest score over all possible answers. When even
    that is above the cut-off the set would be empty and every class is given.
    """
    rng, results = np.random.default_rng(0), []
    for _ in range(splits):
        order = rng.permutation(len(scores))
        fit, rest = order[: len(order) // 2], order[len(order) // 2:]
        cut = conformal_quantile(scores[fit], level)
        if cut is None:
            return None
        results.append(np.mean((scores[rest] <= cut) | (lowest[rest] > cut)))
    return float(np.mean(results))


# ----------------------------------------------------------------- inputs ---


def plain(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def show(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else json.dumps(value)


@dataclass
class Column:
    """One input: its type, its unit and what the training data held."""
    name: str
    type: str
    required: bool = True
    unit: str | None = None
    limits: tuple[float, float] | None = None  # refuse outside; None when unknown
    stated: bool = False                       # the owner wrote the limits down
    seen: tuple[float, float] | None = None
    allowed: list[Any] | None = None
    known: set[Any] | None = None              # every value seen, when they are too many to list
    typical: Any = None

    @property
    def kind(self) -> str:
        return KINDS[self.type]

    def learn(self, values: pd.Series) -> None:
        values = values.dropna()
        if values.empty:
            return
        distinct = [plain(v) for v in sorted(values.unique())]
        numeric = self.kind in ("number", "integer")
        if len(distinct) <= (2 if numeric else MAX_CATEGORIES):
            # A number that only ever took one or two values is a code, not a scale.
            self.allowed, self.typical = distinct, plain(values.mode().iloc[0])
        elif not numeric:
            self.known = set(distinct)
        else:
            low, high = distinct[0], distinct[-1]
            self.seen = (low, high)
            middle = float(values.median())
            self.typical = round(middle) if self.kind == "integer" else middle
            if self.limits is None:
                width = high - low
                self.limits = (max(low - width, 0) if low >= 0 else low - width, high + width)

    def schema(self) -> dict:
        out: dict[str, Any] = {"type": self.kind}
        words = [f"In {self.unit}." if self.unit else ""]
        if self.allowed:
            out["enum"] = self.allowed
            words.append("Only these values were in the training data.")
        if self.seen:
            words.append(f"Training data ran from {show(self.seen[0])} to {show(self.seen[1])}; "
                         "outside that the answer carries a warning.")
        if self.known:
            words.append(f"Training data held {len(self.known):,} different values; any other "
                         "carries a warning.")
        if self.limits:
            out["minimum"], out["maximum"] = self.limits
        if text := " ".join(filter(None, words)):
            out["description"] = text
        return out

    def check(self, value: Any) -> tuple[Any, str | None, str | None]:
        """Returns (value to use, problem, warning)."""
        got = {bool: "boolean", str: "string", type(None): "null", dict: "object",
               list: "array"}.get(type(value), "number")
        if self.kind in ("number", "integer"):
            if got != "number":
                return None, f"{self.name} must be a {self.kind}, not {got} {show(value)[:60]}.", None
            try:
                number = float(value)
            except OverflowError:
                number = math.inf
            if not math.isfinite(number):
                return None, f"{self.name} must be a finite number.", None
            if self.kind == "integer":
                if number != int(number) or abs(number) >= (2**31 if self.type == "integer"
                                                            else 2**53):
                    return None, f"{self.name} must be a whole number, not {show(value)}.", None
                number = int(number)
            value = number
        elif got != self.kind:
            return None, f"{self.name} must be a {self.kind}, not {got} {show(value)[:60]}.", None

        if self.allowed is not None:
            gap = (abs(self.allowed[-1] - self.allowed[0]) if self.kind == "number" else 0)
            if value not in self.allowed and not any(
                    gap and abs(value - a) <= gap / 100 for a in self.allowed):
                return None, (f"{self.name} is {show(value)[:60]}, which was never in the training "
                              f"data. It has only seen {', '.join(map(show, self.allowed))}."), None
        if self.known is not None and value not in self.known:
            return value, None, (f"{self.name} is {show(value)[:60]}, which was never in the "
                                 "training data.")
        if self.limits and not self.limits[0] <= value <= self.limits[1]:
            if self.stated:
                return None, (f"{self.name} is {show(value)}, outside the limits the project "
                              f"set ({show(self.limits[0])} to {show(self.limits[1])})."), None
            if self.seen[0] >= 0 > value:
                return None, (f"{self.name} is {show(value)}, and no value in the training data "
                              "was negative."), None
            return None, (f"{self.name} is {show(value)}, more than a whole range width outside "
                          f"the training data ({show(self.seen[0])} to {show(self.seen[1])}). It is "
                          "probably in another unit or scale, and that cannot be confirmed."), None
        if self.seen and not self.seen[0] <= value <= self.seen[1]:
            return value, None, (f"{self.name} is {show(value)}, outside the training data "
                                 f"({show(self.seen[0])} to {show(self.seen[1])}).")
        return value, None, None


class Joint:
    """Do the numbers in a row fit together the way they did in training?

    Each numeric input is compared with what a linear fit on the others
    suggests. This finds some swapped columns and unit slips whose values are
    each within range. It cannot find those that keep the row plausible.
    """

    def __init__(self, X: pd.DataFrame, columns: list[Column]):
        self.names = [c.name for c in columns if c.kind in ("number", "integer")
                      and X[c.name].nunique() > 1]
        self.usable = len(self.names) > 1 and len(X) >= 5 * len(self.names)
        if not self.usable:
            return
        A = X[self.names].astype(float).fillna(X[self.names].median()).to_numpy()
        self.mean, self.sd = A.mean(0), A.std(0)
        cov = np.cov(((A - self.mean) / self.sd).T)
        self.precision = np.linalg.inv(cov + 1e-3 * np.eye(len(self.names)))
        self.worst = JOINT_MARGIN * np.abs(self.residuals(A)).max(0)

    def residuals(self, A: np.ndarray) -> np.ndarray:
        return ((A - self.mean) / self.sd) @ self.precision / np.sqrt(np.diag(self.precision))

    def check(self, row: dict[str, Any]) -> str | None:
        if not self.usable or any(row.get(n) is None for n in self.names):
            return None
        excess = np.abs(self.residuals(np.array([[float(row[n]) for n in self.names]])))[0]
        excess = excess / self.worst
        if excess.max() <= 1:
            return None
        odd = [self.names[i] for i in np.argsort(-excess)[:3] if excess[i] > 1]
        return (f"{', '.join(odd)}: does not fit with the other inputs the way it did in every "
                "training row. Two inputs may be swapped, or one may be in another unit.")


# -------------------------------------------------------------- the model ---


def read_settings(root: Path) -> dict:
    """The optional model_tool.toml, where the owner writes down what data cannot say."""
    path = root / SETTINGS
    if not path.is_file():
        return {}
    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
        units, limits = settings.get("units", {}), settings.get("limits", {})
        if not all(isinstance(u, str) and u.strip() for u in units.values()):
            raise ValueError("every entry under [units] must be text")
        for name, pair in limits.items():
            if not (isinstance(pair, list) and len(pair) == 2
                    and all(type(v) in (int, float) and math.isfinite(v) for v in pair)
                    and pair[0] < pair[1]):
                raise ValueError(f"limits for {name} must be [lowest, highest], two plain numbers")
    except (ValueError, TypeError, AttributeError) as exc:
        raise ToolError(f"{path}: {exc}") from None
    unknown = set(settings) - {"predicts", "description", "not_for", "unit", "units", "limits"}
    if unknown:
        raise ToolError(f"{path}: unknown setting {', '.join(sorted(unknown))}.")
    return settings


class ModelTool:
    """Everything the four tools need to know about one model."""

    def __init__(self, model: str, root: Path, script: Path | None = None):
        self.root = root
        self.found = find_model(model, root)
        self.settings = read_settings(root)
        try:
            self.model = mlflow.pyfunc.load_model(str(self.found.folder))
        except Exception as exc:
            raise ToolError(f"{model} could not be loaded: {exc}") from exc
        if self.model.metadata.model_id != self.found.model_id:
            raise ToolError(f"The files of {model} belong to another model, so it is not served.")
        self.columns = self.read_signature(self.model.metadata.signature)
        self.names = [c.name for c in self.columns]

        try:
            raw = self.model.get_raw_model()
        except Exception:  # not every flavour has one
            raw = None
        self.task, self.classes = "unknown", None
        self.predict_proba = None
        try:
            from sklearn.base import is_classifier, is_regressor
            self.task = ("classification" if is_classifier(raw) else
                         "regression" if is_regressor(raw) else "unknown")
        except (AttributeError, TypeError):
            pass
        if self.task == "classification":
            self.classes = [plain(c) for c in raw.classes_]
            if hasattr(raw, "predict_proba"):
                self.predict_proba = raw.predict_proba

        self.reference = load_reference(script or root / "train.py", self.found.run, self.names)
        if self.reference.problem is None:
            confirm(self.reference, self.found.run.data.metrics, *self.score(self.reference.X_test))
        self.learn()

    def read_signature(self, signature: Any) -> list[Column]:
        if signature is None or signature.inputs is None or signature.inputs.is_tensor_spec():
            raise ToolError("The model has no signature with named columns, so its inputs cannot "
                            "be checked. Log it again with an input_example that is a DataFrame.")
        columns = []
        for spec in signature.inputs.inputs:
            kind = getattr(spec.type, "name", str(spec.type))
            if spec.name is None or kind not in KINDS:
                raise ToolError(f"Input {spec.name or '(unnamed)'} has type {kind}, which these "
                                f"tools cannot check. They handle {', '.join(KINDS)}.")
            columns.append(Column(spec.name, kind, spec.required))
        if signature.outputs is not None and len(signature.outputs.inputs) > 1:
            raise ToolError("The model has more than one output, which these tools do not handle.")
        for section in ("units", "limits"):
            unknown = set(self.settings.get(section, {})) - {c.name for c in columns}
            if unknown:
                raise ToolError(f"{SETTINGS}: [{section}] names {', '.join(sorted(unknown))}, "
                                "which the model does not take.")
        for column in columns:
            column.unit = self.settings.get("units", {}).get(column.name)
            if limits := self.settings.get("limits", {}).get(column.name):
                column.limits, column.stated = tuple(limits), True
        return columns

    def learn(self) -> None:
        self.joint = None
        self.cut = self.coverage = None
        ref = self.reference
        if ref.problem:
            self.no_range = f"There is no uncertainty range, because {ref.problem}."
            return
        for column in self.columns:
            column.learn(ref.X_train[column.name])
        self.joint = Joint(ref.X_train, self.columns)

        predicted, proba = self.score(ref.X_test)
        if self.task == "regression":
            scores = np.abs(ref.y_test.astype(float) - predicted.astype(float))
            lowest = np.zeros(len(scores))
        elif proba is not None:
            truth = [self.classes.index(plain(y)) for y in ref.y_test]
            scores, lowest = 1 - proba[np.arange(len(truth)), truth], 1 - proba.max(1)
        else:
            self.no_range = ("There is no uncertainty range: the model gives no probabilities "
                             "and is not a scikit-learn style regressor.")
            return
        # A model's error on a row it was trained on says nothing about new cases.
        scores, lowest = scores[ref.unseen], lowest[ref.unseen]
        self.cut = conformal_quantile(scores)
        self.coverage = halves_coverage(scores, lowest)
        if self.cut is None:
            also = len(ref.unseen) - len(scores)
            self.no_range = (f"There is no uncertainty range: {len(scores)} held-out rows are "
                             f"too few for {LEVEL:.0%}"
                             + (f", as {also} test rows were also training rows." if also else "."))

    def frame(self, rows: list[dict]) -> pd.DataFrame:
        X = pd.DataFrame(rows, columns=self.names)
        return X.astype({c.name: DTYPES[c.type] for c in self.columns
                         if DTYPES[c.type].startswith("float") or X[c.name].notna().all()})

    def score(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        predicted = np.asarray(self.model.predict(X))
        if predicted.size != len(X):
            raise ToolError("The model gives more than one number per row, which these tools "
                            "do not handle.")
        return predicted.reshape(len(X)), self.predict_proba(X) if self.predict_proba else None

    # ------------------------------------------------------- descriptions ---

    @property
    def target(self) -> str:
        return self.settings.get("predicts") or self.reference.target or "its target"

    def label(self, value: Any) -> str:
        names = self.reference.class_names
        if names and set(self.classes) == set(names):
            return names[value]
        return str(value)

    def named(self) -> bool:
        return self.label(self.classes[0]) != str(self.classes[0]) or all(
            isinstance(c, str) for c in self.classes)

    def summary(self) -> str:
        what = f"Predicts {self.target}"
        if self.task == "classification":
            options = [self.label(c) if isinstance(c, str) or not self.named()
                       else f"{self.label(c)} (class {c})" for c in self.classes]
            what += f", one of: {', '.join(options)}"
        elif self.task == "regression":
            what += f", a number{' in ' + self.settings['unit'] if 'unit' in self.settings else ''}"
        about = self.settings.get("description") or self.reference.about
        return (f"{what}, from {len(self.columns)} inputs, with the model {self.found.name}"
                f"{' version ' + self.found.version if self.found.version else ''}."
                + (f" {about}" if about else ""))

    def limits_of_use(self) -> list[str]:
        out = ["It does not say what causes the outcome. Changing an input in real life need not "
               "change the outcome the way the prediction changes.",
               "It gives an estimate from past data, not a decision, and knows nothing beyond "
               "the inputs listed.",
               "It has not been tested on inputs unlike its training data."]
        if self.task == "classification" and not self.named():
            out.append("The project has not recorded what the class numbers mean. Do not guess.")
        if "not_for" in self.settings:
            out.append(self.settings["not_for"])
        return out

    def trace(self) -> dict:
        return {"name": self.found.name, "run_id": self.found.run.info.run_id,
                "model_id": self.found.model_id, "model_version": self.found.version}

    def notes(self) -> list[str]:
        out = []
        if self.reference.problem:
            out.append(f"Inputs were checked for type only, because {self.reference.problem}.")
        missing = [c.name for c in self.columns if c.kind != "string" and not c.unit]
        if missing:
            out.append("The project has not recorded units for "
                       + ("any input" if len(missing) == len(self.columns)
                          else ", ".join(missing[:8]) + (" and others" if len(missing) > 8 else ""))
                       + ". Send values on the scale of the training data.")
        return out

    def describe(self) -> dict:
        ref, inputs = self.reference, []
        for c in self.columns:
            entry = {"name": c.name, "type": c.kind, "required": c.required, "unit": c.unit}
            if c.seen:
                entry["seen_in_training"] = list(c.seen)
            if c.limits:
                entry["refused_outside"] = list(c.limits)
            if c.allowed:
                entry["only_values_seen"] = c.allowed
            if c.known:
                entry["different_values_seen"] = len(c.known)
            if c.typical is not None:
                entry["typical"] = c.typical
            inputs.append(entry)
        if self.cut is None:
            uncertainty: dict = {"available": False, "reason": self.no_range}
        else:
            uncertainty = {
                "available": True, "method": self.method(), "meant_to_cover": LEVEL,
                "measured_coverage": round(self.coverage, 3) if self.coverage else None,
                "measured_how": "500 random splits of the held-out rows, calibrating on one half "
                                "and counting on the other",
                "held_out_rows": int(ref.unseen.sum()),
                "means": "Over many cases like the training data, about this share of true values "
                         "fall in the range. It is not a promise about any one case, and it is "
                         "withheld when an input is unlike the training data."}
            if "mlflow.parentRunId" in self.found.run.data.tags:
                uncertainty["caution"] = ("This run is part of a sweep. If it was picked by its "
                                          "score on the same held-out rows, the range is a little "
                                          "too narrow.")
        return {
            "predicts": self.summary(), "does_not": self.limits_of_use(), "inputs": inputs,
            "uncertainty": uncertainty, "test_metrics": self.found.run.data.metrics,
            "training_rows": None if ref.problem else len(ref.X_train),
            "ranges_come_from": None if ref.problem else
                "load_data in train.py, whose test rows still give this run's logged "
                + ", ".join(ref.checked) + ". A change to the training rows alone would not show.",
            "notes": self.notes(), "model": self.trace(),
            "loaded_from": f"This project's own tracking store ({self.found.store}). A model file "
                           "can run code when loaded, so nothing else is accepted."}

    def method(self) -> str:
        if self.task == "regression":
            return ("Split conformal: the prediction plus or minus the error that "
                    f"{LEVEL:.0%} of the held-out rows stayed within. The width is the same for "
                    "every case.")
        return ("Split conformal: every class whose probability is as high as the true class had "
                f"in {LEVEL:.0%} of the held-out rows. All classes are listed when none is.")

    # -------------------------------------------------------------- calls ---

    def check(self, inputs: Any, units: Any = None) -> tuple[dict, list[str], list[str]]:
        """Returns (row, problems, warnings). Any problem means the call is refused."""
        if not isinstance(inputs, dict):
            return {}, ["inputs must be an object with one entry per column."], []
        units = {} if units is None else units
        if not isinstance(units, dict):
            return {}, ["units must be an object that gives the unit of each input."], []
        row, problems, warnings = {}, [], []
        for name in sorted(set(inputs) - set(self.names)):
            problems.append(f"{name[:60]} is not an input of this model.")
        for name in sorted(set(units) - {c.name for c in self.columns if c.unit}):
            problems.append(f"A unit was given for {name[:60]}, but the project has not recorded "
                            "one, so it cannot be confirmed.")
        for c in self.columns:
            if c.name not in inputs:
                if c.required:
                    problems.append(f"{c.name} is missing.")
                row[c.name] = None
                continue
            if c.unit and c.name not in units:
                problems.append(f"Say which unit {c.name} is in, under units. The model expects "
                                f"{c.unit}.")
            elif c.unit and units[c.name] != c.unit:
                problems.append(f"{c.name} is in {show(units[c.name])[:40]}, but the model expects "
                                f"{c.unit}. Convert it at the source; nothing is converted here.")
            row[c.name], problem, warning = c.check(inputs[c.name])
            problems += [problem] if problem else []
            warnings += [warning] if warning else []
        if not problems and self.joint and (odd := self.joint.check(row)):
            warnings.append(odd)
        return row, problems, warnings

    def refusal(self, problems: list[str]) -> dict:
        return {"status": "refused", "problems": problems,
                "what_to_do": "No prediction was made. Go back to where the values came from. Do "
                              "not change a number just to make it pass.",
                "model": self.trace()}

    def no_number(self, predicted: np.ndarray) -> str | None:
        odd = [] if self.task == "classification" else [
            v for v in map(plain, predicted) if isinstance(v, float) and not math.isfinite(v)]
        return f"The model gave {odd[0]} for these inputs, which is no prediction." if odd else None

    def answer(self, predicted: Any, proba: np.ndarray | None) -> dict:
        predicted = plain(predicted)
        if self.task != "classification":
            out = {"value": predicted}
            if "unit" in self.settings:
                out["unit"] = self.settings["unit"]
            return out
        out = {"class": predicted, "meaning": self.label(predicted) if self.named() else None}
        if proba is not None:
            out["probabilities"] = {self.label(c): round(float(p), 4)
                                    for c, p in zip(self.classes, proba)}
        return out

    def uncertainty(self, predicted: Any, proba: np.ndarray | None, warnings: list[str]) -> dict:
        if self.cut is None:
            return {"available": False, "reason": self.no_range}
        if warnings:
            return {"available": False, "reason": "Withheld, because an input is unlike the "
                    "training data and the range was only calibrated on data like it."}
        out: dict = {"available": True, "meant_to_cover": LEVEL}
        if self.task == "regression":
            out |= {"low": float(predicted) - self.cut, "high": float(predicted) + self.cut}
        else:
            chosen = [self.label(c) for c, p in zip(self.classes, proba) if 1 - p <= self.cut]
            out["possible_classes"] = chosen or [self.label(c) for c in self.classes]
        return out

    def predict(self, inputs: Any, units: Any) -> dict:
        row, problems, warnings = self.check(inputs, units)
        if problems:
            return self.refusal(problems)
        predicted, proba = self.score(self.frame([row]))
        if problem := self.no_number(predicted):
            return self.refusal([problem])
        first = proba[0] if proba is not None else None
        return {"status": "answered_with_warnings" if warnings else "answered",
                "prediction": self.answer(predicted[0], first),
                "uncertainty": self.uncertainty(predicted[0], first, warnings),
                "warnings": warnings, "notes": self.notes(), "model": self.trace()}

    def explain(self, inputs: Any, units: Any) -> dict:
        row, problems, warnings = self.check(inputs, units)
        if problems:
            return self.refusal(problems)
        columns = [c for c in self.columns if c.typical is not None and row[c.name] is not None]
        if not columns:
            return {"status": "refused", "problems": [
                f"There is nothing to compare with, because {self.reference.problem}."],
                "model": self.trace()}
        typical = {c.name: c.typical for c in columns}
        rows = [row, {**row, **typical}] + [{**row, c.name: c.typical} for c in columns]
        predicted, proba = self.score(self.frame(rows))
        if problem := self.no_number(predicted):
            return self.refusal([problem])
        if self.task == "classification" and proba is not None:
            chosen = self.classes.index(plain(predicted[0]))
            values, measure = proba[:, chosen], f"probability of {self.label(self.classes[chosen])}"
        elif self.task == "classification":
            values, measure = (predicted == predicted[0]).astype(float), "same class (1) or not (0)"
        else:
            values, measure = predicted.astype(float), self.target
        effects = [{"input": c.name, "value": row[c.name], "typical": c.typical,
                    "with_typical_value": float(v), "moved_it_by": float(values[0] - v)}
                   for c, v in zip(columns, values[2:])]
        effects.sort(key=lambda e: -abs(e["moved_it_by"]))
        total, actual = sum(e["moved_it_by"] for e in effects), float(values[0] - values[1])
        gap = abs(total - actual) > max(abs(total), abs(actual)) / 2
        return {"status": "answered_with_warnings" if warnings else "answered",
                "prediction": self.answer(predicted[0], proba[0] if proba is not None else None),
                "measured_in": measure, "effects": effects,
                "sum_of_effects": total, "difference_from_all_typical": actual,
                "caution": "The single effects add up to something quite different from what all "
                           "inputs did together, so do not present them as the reasons for this "
                           "prediction." if gap else None,
                "method": METHOD, "limits": METHOD_LIMITS,
                "warnings": warnings, "model": self.trace()}

    def check_input(self, inputs: Any, units: Any) -> dict:
        _, problems, warnings = self.check(inputs, units)
        return {"status": "would_be_refused" if problems else
                "would_carry_warnings" if warnings else "fine",
                "problems": problems, "warnings": warnings, "notes": self.notes(),
                "model": self.trace()}


# -------------------------------------------------------------- the tools ---


class Tools:
    """The tool list, the calls and the log."""

    def __init__(self, model: ModelTool, log: Path):
        self.model, self.log, self.client = model, log, None

    def list(self) -> list[dict]:
        m = self.model
        united = {c.name: {"type": "string", "enum": [c.unit]} for c in m.columns if c.unit}
        arguments: dict[str, Any] = {"inputs": {
            "type": "object", "properties": {c.name: c.schema() for c in m.columns},
            "required": [c.name for c in m.columns if c.required], "additionalProperties": False}}
        if united:
            arguments["units"] = {
                "type": "object", "properties": united, "additionalProperties": False,
                "required": [c.name for c in m.columns if c.unit and c.required],
                "description": "The unit each value is really in, checked against what the model "
                               "was trained on. State what your source says, do not copy this list."}
        schema = {"type": "object", "properties": arguments, "required": list(arguments),
                  "additionalProperties": False}
        predict = {**schema, "properties": {**arguments, "reference": {
            "type": "string", "maxLength": 200,
            "description": "Optional. Your own ID for this case, logged with the prediction so "
                           "the real outcome can be matched to it later."}}}
        about, never = m.summary(), " ".join(m.limits_of_use())
        hints = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
                 "openWorldHint": False}
        return [{"name": n, "title": t, "description": d, "inputSchema": s, "annotations": hints}
                for n, t, d, s in (
            ("describe_model", f"About the model behind {m.target}",
             f"{about} Call this first: it lists the inputs, the ranges and values the model has "
             "seen, how good it is and what it must not be used for.",
             {"type": "object", "properties": {}, "additionalProperties": False}),
            ("predict", f"Predict {m.target}",
             f"{about} {never} Refuses missing columns, wrong types, unseen categories and values "
             "whose unit it cannot confirm. Read status and warnings before you act on the "
             "number, and tell the person about them.", predict),
            ("explain_prediction", f"What moved this prediction of {m.target}",
             f"Which inputs moved one prediction, and by how much. {METHOD} {METHOD_LIMITS}",
             schema),
            ("check_input", f"Check inputs for {m.target}",
             "Runs the same checks as predict on one set of inputs, without predicting.", schema))]

    def call(self, name: str, arguments: Any) -> tuple[dict, bool]:
        """Run one tool. Returns (result, is_error)."""
        arguments = {} if arguments is None else arguments
        allowed = {"describe_model": set(), "predict": {"inputs", "units", "reference"}}.get(
            name, {"inputs", "units"})
        reference = arguments.get("reference") if isinstance(arguments, dict) else None
        try:
            if not isinstance(arguments, dict):
                result = self.model.refusal(["arguments must be an object."])
            elif extra := sorted(set(arguments) - allowed):
                result = self.model.refusal([f"{', '.join(extra)[:200]} is not an argument of "
                                             f"{name}. Put the model's inputs under inputs."])
            elif reference is not None and not (isinstance(reference, str)
                                                and len(reference) <= 200):
                result = self.model.refusal(["reference must be text of at most 200 characters."])
            elif name == "describe_model":
                result = self.model.describe()
            else:
                run = {"predict": self.model.predict, "explain_prediction": self.model.explain,
                       "check_input": self.model.check_input}[name]
                result = run(arguments.get("inputs"), arguments.get("units"))
        except Exception as exc:  # the model's own code failed: say so, keep serving
            traceback.print_exc()
            result = {"status": "failed", "problems": [
                f"The model could not answer ({type(exc).__name__}). No prediction was made."],
                "model": self.model.trace()}
        # NaN and Infinity are not JSON, and one of them would make the client drop the answer.
        result = json.loads(json.dumps(result), parse_constant=str)
        call_id = str(uuid.uuid4())
        result = {"prediction_id" if name == "predict" else "call_id": call_id, **result}
        try:
            self.write(call_id, name, arguments, reference, result)
        except OSError as exc:
            print(f"gradflo: cannot write {self.log}: {exc}", file=sys.stderr)
            return {"status": "failed", "problems": [
                "The call could not be logged, so no answer is given. The project's owner needs "
                "to fix the log file."], "model": self.model.trace()}, True
        return result, result.get("status") in ("refused", "failed")

    def write(self, call_id: str, name: str, arguments: Any, reference: Any, result: dict) -> None:
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "id": call_id,
            "tool": name, "client": self.client, "reference": reference,
            "status": result.get("status", "answered"), **self.model.trace(),
            "inputs": arguments.get("inputs") if isinstance(arguments, dict) else arguments,
            "units": arguments.get("units") if isinstance(arguments, dict) else None,
            **{k: result.get(k) for k in ("prediction", "uncertainty", "warnings", "problems")}}
        # NaN and Infinity are not JSON; keep them as text.
        entry = json.loads(json.dumps(entry), parse_constant=str)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as out:
            out.write(json.dumps(entry) + "\n")


# --------------------------------------------------------------- protocol ---


def respond(tools: Tools, message: Any) -> dict | None:
    """Answer one JSON-RPC message, or None when it needs no answer."""
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
        if isinstance(message, dict) and ("result" in message or "error" in message):
            return None  # an answer to something; this server never asks
        return failure(None, -32600, "Not a JSON-RPC request.")
    if "id" not in message:
        return None  # a notification
    request, method = message["id"], message["method"]
    if not isinstance(request, (str, int, float, type(None))) or request != request or \
            request in (math.inf, -math.inf):
        return failure(None, -32600, "The id must be text or a number.")
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return failure(request, -32602, "params must be an object.")
    if method == "initialize":
        asked = params.get("protocolVersion")
        info = params.get("clientInfo")
        tools.client = str(info.get("name"))[:100] if isinstance(info, dict) else None
        result: dict = {
            "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "gradflo-" + re.sub(r"[^a-z0-9]+", "-",
                                                       tools.model.found.name.lower()).strip("-"),
                           "version": __version__},
            "instructions": "Call describe_model before the first predict. If a call is refused, "
                            "go back to the source of the values; do not adjust them to pass."}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tools.list()}
    elif method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str) or name not in {t["name"] for t in tools.list()}:
            return failure(request, -32602, f"There is no tool {str(name)[:60]!r}.")
        content, is_error = tools.call(name, params.get("arguments"))
        result = {"content": [{"type": "text", "text": json.dumps(content)}],
                  "structuredContent": content, "isError": is_error}
    else:
        return failure(request, -32601, f"{method[:60]} is not supported.")
    return {"jsonrpc": "2.0", "id": request, "result": result}


def failure(request: Any, code: int, text: str) -> dict:
    return {"jsonrpc": "2.0", "id": request, "error": {"code": code, "message": text}}


def serve(tools: Tools, lines: Any, out: Any) -> None:
    for line in lines:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            answer = failure(None, -32700, "Not JSON.")
        else:
            try:
                answer = respond(tools, message)
            except Exception:  # one bad message must not end the session
                traceback.print_exc()
                answer = failure(None, -32603, "The server could not handle this message.")
        if answer is not None:
            out.write(json.dumps(answer).encode() + b"\n")
            out.flush()


@contextlib.contextmanager
def private_stdout():
    """Give the protocol the real stdout and send every other print to stderr."""
    sys.stdout.flush()
    channel = os.dup(1)
    os.dup2(2, 1)
    try:
        with os.fdopen(channel, "wb", closefd=False) as out:
            yield out
    finally:
        sys.stdout.flush()
        os.dup2(channel, 1)
        os.close(channel)


def client_config(model: str, root: Path) -> dict:
    # -P keeps Python from importing out of whatever folder the client starts in.
    return {"mcpServers": {re.sub(r"[^A-Za-z0-9]+", "-", root.name).strip("-") or "model": {
        "command": sys.executable,
        "args": ["-P", "-m", "gradflo.tools_server", model, "--project", str(root)]}}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gradflo.tools_server", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="run ID, models:/name/version or models:/name@alias")
    parser.add_argument("--project", type=Path, help="the project's folder (default: this one)")
    parser.add_argument("--script", type=Path,
                        help="the script with load_data (default: the project's train.py)")
    parser.add_argument("--log", type=Path,
                        help="where calls are logged (default: .gradflo/tool_calls.jsonl)")
    parser.add_argument("--show", action="store_true", help="print what the agent will see")
    parser.add_argument("--config", action="store_true", help="print the client configuration")
    args = parser.parse_args(argv)
    root = args.project.resolve() if args.project else local.project_root()
    if args.config:
        print(json.dumps(client_config(args.model, root), indent=2))
        return 0
    script, log = (p.resolve() if p else None for p in (args.script, args.log))
    local.load_dotenv(root / ".env")
    os.environ.update({k: v for k, v in local.child_env().items() if k.lower() == "no_proxy"})
    with private_stdout() as out:
        try:
            os.chdir(root)  # load_data may read files next to it, as when training
            tools = Tools(ModelTool(args.model, root, script),
                          log or root / ".gradflo" / "tool_calls.jsonl")
        except (ToolError, OSError) as exc:
            print(f"gradflo: {exc}", file=sys.stderr)
            return 2
        if args.show:
            out.write(json.dumps({"tools": tools.list(), "describe_model": tools.model.describe()},
                                 indent=2).encode() + b"\n")
            return 0
        if problem := tools.model.reference.problem:
            print(f"gradflo: serving with type checks only, because {problem}.", file=sys.stderr)
        with contextlib.suppress(KeyboardInterrupt, BrokenPipeError):
            serve(tools, sys.stdin.buffer, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
