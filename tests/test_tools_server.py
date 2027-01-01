"""The model tools: what they refuse, what they warn about and what they claim."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from mcp import Client, MCPError, StdioServerParameters, stdio_client, types

from gradflo import local, scaffold
from gradflo import tools_server as ts

HERE = Path(__file__).resolve().parent
GOOD = {"distance": 6.0, "weight": 3.0, "stops": 2, "vehicle": "van", "rush_hour": False}
UNITS = {"distance": "km", "weight": "kg"}
# What MLflow and the scripts print is UTF-8, also where Windows would assume something else.
UTF8 = {"text": True, "encoding": "utf-8", "errors": "replace"}


@pytest.fixture(autouse=True)
def own_environment(monkeypatch):
    """Leave the tracking URI the way other tests had it."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    before = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    yield
    mlflow.set_tracking_uri(before[0])
    mlflow.set_registry_uri(before[1])


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    """A project with three real runs, made through a gradflo MLflow server.

    Returns (folder, run IDs). The server is stopped again: the tools must work without it.
    """
    root = tmp_path_factory.mktemp("projects") / "made up deliveries"
    shutil.copytree(HERE / "made_up_deliveries", root, ignore=scaffold.SKIP)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    env = local.child_env() | {"MLFLOW_DISABLE_TELEMETRY": "true"}
    server, uri, _ = local.start_mlflow(root / ".gradflo", 5600 + os.getpid() % 3000, env, root)
    runs = {}
    try:
        env["MLFLOW_TRACKING_URI"] = uri
        for name, script, args in (
                ("deliveries", root / "train.py", []),
                ("classification", scaffold.TEMPLATE_FILES / "classification" / "train.py",
                 ["--model", "logreg"]),
                ("regression", scaffold.TEMPLATE_FILES / "regression" / "train.py",
                 ["--model", "ridge", "--test-size", "0.3", "--seed", "7"])):
            out = subprocess.run([sys.executable, str(script), *args], cwd=root, env=env, **UTF8,
                                 capture_output=True, check=True).stdout
            runs[name] = out.split("MLflow run: ")[1].split()[0]
        register = ("import mlflow, sys; c = mlflow.MlflowClient(); "
                    "v = mlflow.register_model(f'runs:/{sys.argv[1]}/model', 'delivery-time'); "
                    "c.set_registered_model_alias('delivery-time', 'live', v.version)")
        subprocess.run([sys.executable, "-c", register, runs["deliveries"]], env=env, check=True,
                       capture_output=True)
    finally:
        # Not local.stop: it makes the whole test process ignore Ctrl-C.
        server.terminate()
        server.wait(timeout=20)
    return root, runs


@pytest.fixture(scope="session")
def deliveries(project):
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    root, runs = project
    return ts.ModelTool(runs["deliveries"], root)


@pytest.fixture(scope="session")
def cancer(project):
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    root, runs = project
    # The settings file in this folder is about deliveries.
    return ts.ModelTool(runs["classification"], copy_without_settings(root),
                        scaffold.TEMPLATE_FILES / "classification" / "train.py")


def copy_without_settings(root: Path) -> Path:
    other = root.parent / "no settings"
    if not other.exists():
        shutil.copytree(root, other)
        (other / ts.SETTINGS).unlink()
    return other


# --------------------------------------------------- which models it loads ---


def test_it_reads_the_local_store_without_changing_it(project, deliveries, tmp_path, monkeypatch):
    root, runs = project

    def everything():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
                if p.is_file()}

    before = everything()
    monkeypatch.chdir(tmp_path)
    tool = ts.ModelTool(runs["deliveries"], root)
    assert tool.predict(GOOD, UNITS)["model"]["run_id"] == runs["deliveries"]
    client, _, _ = ts.open_store(root)
    with pytest.raises(mlflow.exceptions.MlflowException, match="readonly"):
        client.set_tag(runs["deliveries"], "x", "y")
    assert everything() == before and not list(tmp_path.iterdir())


@pytest.mark.parametrize("model", ["models:/delivery-time/1", "models:/delivery-time@live"])
def test_a_registered_model_keeps_its_version(project, model):
    root, runs = project
    trace = ts.ModelTool(model, root).predict(GOOD, UNITS)["model"]
    assert trace["model_version"] == "1" and trace["run_id"] == runs["deliveries"]


@pytest.mark.parametrize("model", [
    "/tmp/model", "./model", "file:///tmp/model", "https://example.com/model", "s3://bucket/model",
    "runs:/abc/../../x", "models:/m-123", "models:/name"])
def test_a_path_or_url_is_never_loaded(model, project, monkeypatch):
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ts.ToolError, match="only models in the project's own tracking store"):
        ts.ModelTool(model, project[0])


@pytest.mark.parametrize("change", [
    "update logged_models set artifact_location = 'file:///elsewhere/models/m-1/artifacts'",
    "update logged_models set artifact_location = 'mlflow-artifacts:/1/../../../elsewhere'",
    "update model_versions set source = '/elsewhere/model'"])
def test_a_store_entry_that_points_elsewhere_is_not_followed(change, project, tmp_path, monkeypatch):
    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    with sqlite3.connect(root / ".gradflo" / "mlflow.db") as db:
        assert db.execute(change).rowcount
    db.close()
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ts.ToolError, match="not loaded"):
        ts.ModelTool("models:/delivery-time/1", root)


def test_a_whole_experiment_that_points_elsewhere_is_not_followed(project, tmp_path, monkeypatch):
    root, elsewhere = tmp_path / "copy", tmp_path / "elsewhere"
    shutil.copytree(project[0], root)
    shutil.copytree(root / ".gradflo" / "artifacts", elsewhere)
    with sqlite3.connect(root / ".gradflo" / "mlflow.db") as db:
        for table in ("experiments", "logged_models"):
            assert db.execute(f"update {table} set artifact_location = replace(artifact_location, "
                              "'mlflow-artifacts:', ?)", (elsewhere.as_uri(),)).rowcount
    db.close()
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ts.ToolError, match="outside this project"):
        ts.ModelTool(project[1]["deliveries"], root)


def test_a_missing_store_or_run_is_one_plain_line(project, tmp_path):
    with pytest.raises(ts.ToolError, match="Train a model first"):
        ts.ModelTool("0" * 32, tmp_path)
    with pytest.raises(ts.ToolError, match="was not found"):
        ts.ModelTool("0" * 32, project[0])


# ------------------------------------------------------ what it learned ---


def test_the_schema_comes_from_the_signature_and_the_training_data(project, deliveries):
    X = deliveries.reference.X_train
    tools = {t["name"]: t for t in ts.Tools(deliveries, project[0] / "log").list()}
    assert set(tools) == {"describe_model", "predict", "explain_prediction", "check_input"}
    assert all(t["annotations"]["readOnlyHint"] for t in tools.values())
    schema = tools["predict"]["inputSchema"]
    inputs = schema["properties"]["inputs"]
    assert schema["required"] == ["inputs", "units"]
    assert inputs["required"] == list(GOOD) and inputs["additionalProperties"] is False
    assert inputs["properties"]["vehicle"]["enum"] == ["bike", "truck", "van"]
    assert inputs["properties"]["stops"]["type"] == "integer"
    assert (inputs["properties"]["distance"]["minimum"],
            inputs["properties"]["distance"]["maximum"]) == (0, 60)  # the project's own limits
    assert schema["properties"]["units"]["properties"]["distance"]["enum"] == ["km"]
    seen = {c.name: c.seen for c in deliveries.columns}
    assert seen["distance"] == (X["distance"].min(), X["distance"].max())
    description = tools["predict"]["description"]
    assert "delivery time, a number in minutes" in description
    assert "does not say what causes" in description and "Do not plan a real delivery" in description


def test_the_data_must_give_the_metrics_the_run_logged(project, tmp_path):
    root, runs = project
    text = (root / "train.py").read_text(encoding="utf-8")
    changed = tmp_path / "train.py"
    changed.write_text(text.replace("default_rng(7)", "default_rng(8)"))
    tool = ts.ModelTool(runs["deliveries"], root, changed)
    assert "no longer gives the data" in tool.reference.problem
    answer = tool.predict(GOOD, UNITS)
    assert answer["uncertainty"]["available"] is False
    assert "type only" in answer["notes"][0]
    assert all(c.seen is None and c.allowed is None for c in tool.columns)
    # Types are still checked.
    assert tool.predict({**GOOD, "stops": "two"}, UNITS)["status"] == "refused"
    assert tool.explain(GOOD, UNITS)["status"] == "refused"


def test_it_does_not_claim_to_have_checked_the_training_rows(project, tmp_path):
    # Only the test rows can be checked against the run: a vehicle added to the training rows
    # later passes for one the model has seen, so the description has to say so.
    root, runs = project
    changed = tmp_path / "train.py"
    changed.write_text((root / "train.py").read_text(encoding="utf-8").replace(
        "return train_test_split(X, y, test_size=test_size, random_state=seed)",
        "a, b, c, d = train_test_split(X, y, test_size=test_size, random_state=seed)\n"
        "    a.loc[a.index[0], 'vehicle'] = 'drone'\n    return a, b, c, d"))
    tool = ts.ModelTool(runs["deliveries"], root, changed)
    assert tool.predict({**GOOD, "vehicle": "drone"}, UNITS)["status"] == "answered"
    assert "training rows alone would not show" in tool.describe()["ranges_come_from"]


def test_load_data_gets_the_settings_of_the_run(project):
    root, runs = project
    tool = ts.ModelTool(runs["regression"], copy_without_settings(root),
                        scaffold.TEMPLATE_FILES / "regression" / "train.py")
    assert tool.reference.problem is None
    assert tool.reference.checked == ["rmse", "mae", "r2"]
    assert len(tool.reference.X_test) == 133  # 30% of 442, not the default 20%


# --------------------------------------------------------------- the checks ---


@pytest.mark.parametrize("change, message", [
    ({"distance": None}, "distance must be a number, not null"),
    ({"distance": "6"}, "distance must be a number, not string"),
    ({"distance": True}, "distance must be a number, not boolean"),
    ({"distance": float("nan")}, "distance must be a finite number"),
    ({"distance": float("inf")}, "distance must be a finite number"),
    ({"distance": 10**400}, "distance must be a finite number"),
    ({"stops": 2.5}, "stops must be a whole number"),
    ({"stops": -1}, "no value in the training data was negative"),
    ({"stops": 40}, "more than a whole range width outside"),
    ({"rush_hour": 1}, "rush_hour must be a boolean, not number"),
    ({"vehicle": "drone"}, "never in the training data"),
    ({"vehicle": "Van"}, "never in the training data"),
    ({"distance": 61}, "outside the limits the project set"),
    ({"colour": "red"}, "colour is not an input"),
])
def test_predict_refuses_what_it_cannot_read(change, message, deliveries):
    answer = deliveries.predict({**GOOD, **change}, UNITS)
    assert answer["status"] == "refused" and "prediction" not in answer
    assert any(message in p for p in answer["problems"]), answer["problems"]


def test_predict_refuses_a_missing_column(deliveries):
    for name in GOOD:
        row = {k: v for k, v in GOOD.items() if k != name}
        assert f"{name} is missing." in deliveries.predict(row, UNITS)["problems"]


@pytest.mark.parametrize("units, message", [
    (None, "Say which unit distance is in"),
    ({"weight": "kg"}, "Say which unit distance is in"),
    ({**UNITS, "distance": "m"}, 'distance is in "m", but the model expects km'),
    ({**UNITS, "stops": "dozens"}, "has not recorded one"),
    (["km"], "units must be an object"),
])
def test_predict_refuses_a_unit_it_cannot_confirm(units, message, deliveries):
    answer = deliveries.predict(GOOD, units)
    assert answer["status"] == "refused"
    assert any(message in p for p in answer["problems"]), answer["problems"]


def test_outside_the_training_data_is_a_warning_and_no_range(deliveries):
    answer = deliveries.predict({**GOOD, "distance": 45.0, "stops": 9}, UNITS)
    assert answer["status"] == "answered_with_warnings"
    assert len([w for w in answer["warnings"] if "outside the training data" in w]) == 2
    assert isinstance(answer["prediction"]["value"], float)
    assert answer["uncertainty"]["available"] is False
    assert "Withheld" in answer["uncertainty"]["reason"]


def test_values_in_range_that_do_not_fit_together_are_a_warning(cancer):
    X = cancer.reference.X_test
    row = X[(X["mean radius"] > 12) & (X["mean texture"] < 28)].iloc[0].to_dict()
    assert cancer.check(row) == (row, [], [])
    swapped = {**row, "mean radius": row["mean texture"], "mean texture": row["mean radius"]}
    for c in cancer.columns[:2]:  # each value alone is ordinary
        assert c.seen[0] <= swapped[c.name] <= c.seen[1]
    _, problems, warnings = cancer.check(swapped)
    assert not problems and "does not fit with the other inputs" in warnings[0]
    assert "mean radius" in warnings[0]


@pytest.mark.parametrize("tool", ["deliveries", "cancer"])
def test_good_rows_are_not_blocked(tool, request):
    tool = request.getfixturevalue(tool)
    rows = json.loads(tool.reference.X_test.to_json(orient="records", double_precision=15))
    units = {c.name: c.unit for c in tool.columns if c.unit}
    results = [tool.check(row, units) for row in rows]
    assert not [p for _, p, _ in results if p]
    assert sum(bool(w) for _, _, w in results) / len(rows) < 0.1


def test_two_valued_numbers_are_codes_and_may_be_rounded():
    column = ts.Column("sex", "double")
    column.learn(pd.Series([-0.044642, 0.050680, 0.050680]))
    assert column.check(0.0507) == (0.0507, None, None)
    assert "never in the training data" in column.check(1)[1]
    assert "never in the training data" in column.check(0)[1]


def test_an_unseen_value_among_very_many_carries_a_warning():
    column = ts.Column("suburb", "string")
    column.learn(pd.Series([f"S{i}" for i in range(150)]))
    assert column.allowed is None and "enum" not in column.schema()
    assert column.check("S149") == ("S149", None, None)
    value, problem, warning = column.check("Atlantis")
    assert value == "Atlantis" and problem is None and "never in the training data" in warning


# -------------------------------------------------------------- the answers ---


def test_the_prediction_is_the_models_own_and_the_range_is_the_held_out_error(deliveries):
    X = pd.DataFrame([GOOD])
    ref = deliveries.reference
    raw = deliveries.model.get_raw_model()
    answer = deliveries.predict(GOOD, UNITS)
    value = answer["prediction"]["value"]
    assert value == pytest.approx(raw.predict(X)[0]) and answer["prediction"]["unit"] == "minutes"
    errors = np.sort(np.abs(ref.y_test - raw.predict(ref.X_test)))
    assert len(errors) == 160  # so the cut-off is the ceil(161 * 0.9) = 145th smallest
    assert answer["uncertainty"]["high"] - value == pytest.approx(errors[144])
    assert value - answer["uncertainty"]["low"] == pytest.approx(errors[144])
    assert answer["model"]["run_id"] and answer["model"]["model_id"].startswith("m-")


def test_a_class_comes_with_its_meaning_and_the_classes_not_ruled_out(cancer):
    ref = cancer.reference
    answers = [cancer.predict(row, None) for row in ref.X_test.to_dict("records")]
    malignant = next(a for a in answers if a["prediction"]["class"] == 0)
    assert malignant["prediction"]["meaning"] == "malignant"
    assert set(malignant["prediction"]["probabilities"]) == {"malignant", "benign"}
    names = ref.class_names
    assert names == {0: "malignant", 1: "benign"}
    given = [(a["uncertainty"]["possible_classes"], names[y]) for a, y in zip(answers, ref.y_test)
             if a["uncertainty"]["available"]]
    assert np.mean([truth in classes for classes, truth in given]) >= 0.9
    assert all(classes for classes, _ in given)


def test_unnamed_classes_are_not_guessed(project, cancer, monkeypatch):
    monkeypatch.setattr(cancer.reference, "class_names", None)
    assert "Do not guess" in " ".join(cancer.limits_of_use())
    row = cancer.reference.X_test.iloc[0].to_dict()
    assert cancer.predict(row, None)["prediction"]["meaning"] is None


def script_with(folder: Path, body: str, n: int = 200) -> ts.Reference:
    """What the server reads from a train.py with this body."""
    script = folder / "train.py"
    script.write_text(f"import numpy as np, pandas as pd\nrng, n = np.random.default_rng(0), {n}\n"
                      "X = pd.DataFrame({'a': rng.random(n), 'b': rng.random(n)})\n"
                      "y = pd.Series((X['a'] > 0.5).astype(int), name='y')\n" + body)
    return ts.load_reference(script, SimpleNamespace(data=SimpleNamespace(params={})), ["a", "b"])


SPLIT = "load_data = lambda: (X[:150], X[150:], y[:150], y[150:])\n"


def test_a_dict_of_class_names_gives_each_class_its_own_name(cancer, tmp_path, monkeypatch):
    names = script_with(tmp_path, SPLIT + "CLASS_NAMES = {1: 'benign', 0: 'malignant'}").class_names
    monkeypatch.setattr(cancer.reference, "class_names", names)
    assert [cancer.label(c) for c in (0, 1)] == ["malignant", "benign"]
    # Names for other classes than the model has are not used.
    monkeypatch.setattr(cancer.reference, "class_names",
                        script_with(tmp_path, SPLIT + "CLASS_NAMES = {1: 'b', 2: 'm'}").class_names)
    assert not cancer.named()


def test_rows_the_model_was_trained_on_do_not_set_the_range(deliveries, tmp_path, monkeypatch):
    # Every test row but 40 is a training row, on which the error is far too small.
    ref = script_with(tmp_path, "load_data = lambda: (X[:160], X[100:], y[:160], y[100:])\n")
    assert ref.unseen.sum() == 40 and not ref.unseen[:60].any()
    monkeypatch.setattr(deliveries.reference, "unseen", np.arange(160) >= 60)
    before = deliveries.cut, deliveries.coverage
    try:
        deliveries.learn()
        ref = deliveries.reference
        errors = np.sort(np.abs(ref.y_test - deliveries.score(ref.X_test)[0])[60:])
        assert deliveries.cut == pytest.approx(errors[90])  # the ceil(101 * 0.9) = 91st of 100
        assert deliveries.describe()["uncertainty"]["held_out_rows"] == 100
        monkeypatch.setattr(ref, "unseen", np.arange(160) >= 160)
        deliveries.learn()
        answer = deliveries.predict(GOOD, UNITS)["uncertainty"]
        assert not answer["available"] and "160 test rows were also training rows" in answer["reason"]
    finally:
        monkeypatch.undo()
        deliveries.learn()
    assert (deliveries.cut, deliveries.coverage) == before


def test_conformal_quantile():
    scores = np.arange(1, 100)  # 99 rows: the ceil(100 * 0.9) = 90th smallest
    assert ts.conformal_quantile(scores) == 90
    assert ts.conformal_quantile(np.arange(9)) == 8
    assert ts.conformal_quantile(np.arange(8)) is None  # too few rows for 90%


def test_the_range_covers_what_it_says_on_new_rows():
    rng = np.random.default_rng(1)
    covered = [np.mean(rng.exponential(size=200) <= ts.conformal_quantile(rng.exponential(size=99)))
               for _ in range(2000)]
    assert np.mean(covered) == pytest.approx(0.9, abs=0.005)


def test_explanations_are_the_change_when_one_input_is_made_typical(deliveries):
    row = {**GOOD, "distance": 30.0}
    answer = deliveries.explain(row, UNITS)
    raw = deliveries.model.get_raw_model()
    typical = {c.name: c.typical for c in deliveries.columns}
    assert typical["distance"] == deliveries.reference.X_train["distance"].median()
    assert typical["vehicle"] == "van"
    top = answer["effects"][0]
    assert top["input"] == "distance"
    expected = raw.predict(pd.DataFrame([row]))[0] - raw.predict(
        pd.DataFrame([{**row, "distance": typical["distance"]}]))[0]
    assert top["moved_it_by"] == pytest.approx(expected) and expected > 10
    # An input that already has its typical value moved nothing.
    assert next(e for e in answer["effects"] if e["input"] == "vehicle")["moved_it_by"] == 0
    assert "One at a time swap" in answer["method"] and "not the world" in answer["limits"]


def test_an_explanation_says_when_its_parts_do_not_add_up(deliveries, monkeypatch):
    def fake(values):
        monkeypatch.setattr(deliveries, "score", lambda X: (np.array(values), None))
        return deliveries.explain(GOOD, UNITS)["caution"]
    # Given row, all typical, then one row per input. The parts: 10 + 0 + 0 + 0 + 0.
    assert fake([20.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0]) is None
    assert "do not present them as the reasons" in fake([20.0, 25.0, 10.0, 20.0, 20.0, 20.0, 20.0])


def test_check_input_agrees_with_predict_and_gives_no_number(deliveries):
    for row, status in ((GOOD, "fine"), ({**GOOD, "distance": 45.0}, "would_carry_warnings"),
                        ({**GOOD, "vehicle": "drone"}, "would_be_refused")):
        answer = deliveries.check_input(row, UNITS)
        assert answer["status"] == status and "prediction" not in answer


# ------------------------------------------------------------------ the log ---


def test_every_call_is_logged_and_outcomes_can_be_matched(deliveries, tmp_path):
    tools = ts.Tools(deliveries, tmp_path / "new" / "calls.jsonl")
    good, _ = tools.call("predict", {"inputs": GOOD, "units": UNITS, "reference": "order-1"})
    bad, is_error = tools.call("predict", {"inputs": {**GOOD, "distance": float("nan")},
                                           "units": UNITS, "reference": "order-2"})
    assert is_error
    tools.call("describe_model", {})
    tools.call("explain_prediction", {"inputs": GOOD, "units": UNITS})
    tools.call("check_input", {"inputs": GOOD, "units": UNITS})
    tools.call("predict", "nonsense")
    lines = [json.loads(line, parse_constant=lambda c: pytest.fail(c))
             for line in tools.log.read_text(encoding="utf-8").splitlines()]
    assert [e["tool"] for e in lines] == ["predict", "predict", "describe_model",
                                          "explain_prediction", "check_input", "predict"]
    assert lines[0]["id"] == good["prediction_id"] and lines[1]["id"] == bad["prediction_id"]
    assert lines[1]["status"] == "refused" and lines[1]["problems"]
    assert lines[0]["inputs"] == GOOD and lines[0]["run_id"] == good["model"]["run_id"]
    if os.name != "nt":
        assert tools.log.stat().st_mode & 0o077 == 0

    calls = pd.read_json(tools.log, lines=True)
    outcomes = pd.DataFrame({"reference": ["order-1"], "minutes": [25.0]})
    matched = calls[calls["tool"] == "predict"].merge(outcomes, on="reference")
    assert matched["prediction"].iloc[0]["value"] == good["prediction"]["value"]


def test_no_answer_when_the_call_cannot_be_logged(deliveries, tmp_path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    tools = ts.Tools(deliveries, tmp_path / "file" / "calls.jsonl")
    answer, is_error = tools.call("predict", {"inputs": GOOD, "units": UNITS})
    assert is_error and "prediction" not in answer and "could not be logged" in answer["problems"][0]


def test_a_model_that_fails_does_not_stop_the_server(deliveries, tmp_path, monkeypatch):
    monkeypatch.setattr(deliveries, "score", lambda X: 1 / 0)
    answer, is_error = ts.Tools(deliveries, tmp_path / "log").call(
        "predict", {"inputs": GOOD, "units": UNITS})
    assert is_error and answer["status"] == "failed" and "prediction" not in answer


# ------------------------------------------------------------- the settings ---


@pytest.mark.parametrize("text, message", [
    ("units = 3", "model_tool.toml"),
    ("[units]\ndistance = 3", "must be text"),
    ("[units]\nheight = 'm'", "names height"),
    ("[limits]\ndistance = [5, 1]", "must be \\[lowest, highest\\]"),
    # Infinity is not JSON, so a client could not read the tool list.
    ("[limits]\ndistance = [0, inf]", "two plain numbers"),
    ("[limits]\ndistance = ['0', '60']", "two plain numbers"),
    ("unitz = 'km'", "unknown setting unitz"),
])
def test_a_mistake_in_the_settings_is_reported(text, message, project, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(project[0], root)
    (root / ts.SETTINGS).write_text(text, encoding="utf-8")
    with pytest.raises(ts.ToolError, match=message):
        ts.ModelTool(project[1]["deliveries"], root)


# ------------------------------------------------------------- the protocol ---


# The model and a program it starts print on every call; no print may end up in the protocol.
NOISY = """
import os, sys
from gradflo import tools_server as ts
quiet = ts.ModelTool.predict
def predict(self, *given):
    print("hello from the model")
    os.system("echo hello from a child process")
    return quiet(self, *given)
ts.ModelTool.predict = predict
sys.exit(ts.main(sys.argv[1:]))
"""


@pytest.mark.parametrize("mode, protocol", [
    ("auto", "2026-07-28"), ("2026-07-28", "2026-07-28"), ("legacy", "2025-11-25")])
def test_the_official_client_can_use_it_with_new_and_old_versions(mode, protocol, project, deliveries,
                                                                  tmp_path):
    root, runs = project
    script = tmp_path / "train.py"
    script.write_text((root / "train.py").read_text(encoding="utf-8")
                      + "\nprint('hello from train.py')\n", encoding="utf-8")
    log, errors = tmp_path / "calls.jsonl", tmp_path / "errors.txt"
    config = ts.client_config(runs["deliveries"], root)["mcpServers"]["made-up-deliveries"]
    assert config["args"][:3] == ["-P", "-m", "gradflo.tools_server"]
    command = StdioServerParameters(command=config["command"], cwd=tmp_path, args=[
        "-P", "-c", NOISY, *config["args"][3:], "--script", str(script), "--log", str(log)])

    async def talk():
        with errors.open("w") as stderr:
            async with Client(stdio_client(command, errlog=stderr), mode=mode,
                              client_info=types.Implementation(name="test", version="1")) as client:
                assert client.protocol_version == protocol
                if mode != protocol:  # a client told which version to use does not ask for these
                    assert client.server_info.name.startswith("gradflo-")
                    assert "do not adjust them" in client.instructions
                tools = (await client.list_tools()).tools
                results = [await client.call_tool(*call) for call in (
                    ("describe_model", {}), ("predict", {"inputs": GOOD, "units": UNITS}),
                    ("explain_prediction", {"inputs": GOOD, "units": UNITS}),
                    ("check_input", {"inputs": GOOD, "units": UNITS}),
                    ("predict", {"inputs": {**GOOD, "vehicle": "drone"}, "units": UNITS}),
                    ("predict", {"inputs": GOOD, "unit": "km"}))]  # "unit" is not an argument
                with pytest.raises(MCPError, match="There is no tool 'train'"):
                    await client.call_tool("train", {})
                return tools, results

    tools, results = asyncio.run(talk())
    # The agent sees exactly what --show prints.
    assert [t.model_dump(by_alias=True, exclude_none=True) for t in tools] == ts.Tools(
        deliveries, log).list()
    assert [r.is_error for r in results] == [False] * 4 + [True] * 2
    assert all(json.loads(r.content[0].text) == r.structured_content for r in results)
    described, good = (r.structured_content for r in results[:2])
    assert described["uncertainty"]["measured_coverage"] == pytest.approx(0.9, abs=0.03)
    assert good["prediction"] == deliveries.predict(GOOD, UNITS)["prediction"]
    printed = errors.read_text(encoding="utf-8", errors="replace")
    for source in ("train.py", "the model", "a child process"):
        assert f"hello from {source}" in printed
    logged = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(e["client"], e["status"]) for e in logged] == [
        ("test", status) for status in ("answered", "answered", "answered", "fine", "refused", "refused")]


def test_messages_no_client_should_send_do_not_end_the_session(project, tmp_path):
    root, runs = project
    log = tmp_path / "calls.jsonl"
    config = ts.client_config(runs["deliveries"], root)["mcpServers"]["made-up-deliveries"]
    call = {"method": "tools/call"}
    messages = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "raw", "version": "1"}}},
        {"method": "notifications/initialized"},
        {**call, "id": 2, "params": {"name": ["predict"]}},
        {**call, "id": 3, "params": {"name": "predict", "arguments": "nonsense"}},
        {**call, "id": 4, "params": {"name": "predict", "arguments": {
            "inputs": {**GOOD, "distance": float("nan")}, "units": UNITS}}},
        {**call, "id": 5, "params": {"name": "describe_model"}},
        {"id": 6, "method": "resources/list"},
        {"id": 7, "method": "ping"}]
    lines = [json.dumps({"jsonrpc": "2.0", **m}) for m in messages]
    lines[2:2] = ["not json", "[" * 100_000, "[]", "", '{"jsonrpc": "2.0", "id": NaN, "method": "ping"}']
    answers = {}
    with subprocess.Popen([config["command"], *config["args"], "--log", str(log)], cwd=tmp_path,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8") as server:
        server.stdin.write("\n".join(lines) + "\n")
        server.stdin.flush()
        # Closing stdin ends the session, so read the answers first. Every one has to be real JSON.
        while not {1, 2, 3, 4, 5, 6, 7} <= set(answers):
            line = server.stdout.readline()
            assert line, f"the server stopped after {answers}"
            answer = json.loads(line, parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
            answers[answer.get("id")] = answer
        rest, _ = server.communicate(timeout=30)
    assert rest == "" and server.returncode == 0
    assert answers[1]["result"]["protocolVersion"] == "2025-06-18"
    assert answers[2]["error"]["code"] == answers[3]["error"]["code"] == -32602
    assert answers[4]["result"]["isError"] and answers[5]["result"]["isError"] is False
    assert answers[6]["error"]["code"] == -32601 and answers[7]["result"] == {}
    # The package refuses a call that is not one before Gradflo sees it, so 2 and 3 are not logged.
    assert [json.loads(line)["status"] for line in log.read_text(encoding="utf-8").splitlines()] == [
        "refused", "answered"]


def ask(tools, *calls, mode="auto") -> list:
    """Make `calls` in turn through the official client, without starting a process."""
    async def talk():
        async with Client(ts.build_server(tools), mode=mode) as client:
            return [await client.call_tool(*call) for call in calls]
    return asyncio.run(talk())


@pytest.mark.parametrize("mode", ["2026-07-28", "legacy"])
def test_code_that_breaks_does_not_end_the_session(mode, deliveries, tmp_path, monkeypatch):
    tools = ts.Tools(deliveries, tmp_path / "log")

    async def talk():
        async with Client(ts.build_server(tools), mode=mode) as client:
            with monkeypatch.context() as broken:
                broken.setattr(tools, "list", lambda: 1 / 0)
                with pytest.raises(MCPError) as caught:
                    await client.list_tools()
                assert "division" not in str(caught.value)
            return await client.call_tool("describe_model")
    assert asyncio.run(talk()).is_error is False


def test_every_answer_is_json_even_when_a_number_is_not(deliveries, tmp_path, monkeypatch):
    tools = ts.Tools(deliveries, tmp_path / "log")
    monkeypatch.setitem(deliveries.found.run.data.metrics, "mape", float("nan"))
    described, = ask(tools, ("describe_model",))
    assert described.structured_content["test_metrics"]["mape"] == "NaN"
    # A model can answer NaN or infinity; that is not a prediction.
    monkeypatch.setattr(deliveries, "score", lambda X: (np.array([np.nan]), None))
    answer, = ask(tools, ("predict", {"inputs": GOOD, "units": UNITS}))
    assert answer.is_error and "prediction" not in answer.structured_content
    monkeypatch.setattr(deliveries, "score", lambda X: (np.r_[20.0, np.full(len(X) - 1, np.inf)], None))
    assert deliveries.explain(GOOD, UNITS)["status"] == "refused"


def test_calls_run_one_at_a_time_and_do_not_block_the_server(deliveries, tmp_path, monkeypatch):
    tools = ts.Tools(deliveries, tmp_path / "log")
    running, most, release = [], [], threading.Event()

    def slow(X):
        running.append(1)
        most.append(len(running))
        assert release.wait(30)
        running.pop()
        return np.array([20.0]), None
    monkeypatch.setattr(deliveries, "score", slow)

    async def talk():
        async with Client(ts.build_server(tools), mode="legacy") as client:
            calls = [asyncio.create_task(client.call_tool("predict", {
                "inputs": GOOD, "units": UNITS})) for _ in range(3)]
            while not running:
                await asyncio.sleep(0.01)
            await client.list_tools()  # answered while the model is still busy
            assert not any(c.done() for c in calls)
            release.set()
            return await asyncio.gather(*calls)
    assert [a.is_error for a in asyncio.run(talk())] == [False] * 3
    assert most == [1, 1, 1] and len(tools.log.read_text(encoding="utf-8").splitlines()) == 3


def test_startup_problems_are_one_line_on_stderr(tmp_path):
    done = subprocess.run([sys.executable, "-m", "gradflo.tools_server", "/tmp/model",
                           "--project", str(tmp_path)], capture_output=True, **UTF8)
    assert done.returncode == 2 and done.stdout == ""
    assert done.stderr.strip().splitlines()[-1].startswith("gradflo: '/tmp/model' is not a run ID")
