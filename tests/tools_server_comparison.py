"""Bare predict endpoint against the model tools, on 44 made-up agent calls.

    uv run python tests/tools_server_comparison.py

Trains the regression and classification templates and a made-up delivery model
for real, serves each one with `gradflo deploy --mode realtime` and with
gradflo.tools_server, and sends both the same calls. The rows are held-out rows
of each dataset; the mistakes in them were planted by hand, before the first
run. Needs a Python with the `mcp` package somewhere on PATH, for its client.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from gradflo import deploy, local, scaffold
from gradflo import tools_server as ts

HERE = Path(__file__).resolve().parent
KM_KG = {"distance": "km", "weight": "kg"}


def python_with_mcp() -> str | None:
    """A Python that can run the real MCP client, or None."""
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        python = shutil.which("python3", path=folder)
        if python and subprocess.run([python, "-c", "import mcp"], capture_output=True).returncode == 0:
            return python
    return None


def call_tools(python: str, run_id: str, root: Path, calls: list[tuple[str, dict]]) -> dict:
    """Serve one model over stdio and make `calls` with the real client."""
    config = next(iter(ts.client_config(run_id, root)["mcpServers"].values()))
    job = {**config, "calls": [{"name": n, "arguments": a} for n, a in calls]}
    done = subprocess.run([python, str(HERE / "mcp_client.py")], input=json.dumps(job),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    return json.loads(done.stdout)


# ------------------------------------------------------------ the 44 calls ---


def swap(row: dict, a: str, b: str) -> dict:
    return {**row, a: row[b], b: row[a]}


def drop(row: dict, name: str) -> dict:
    return {k: v for k, v in row.items() if k != name}


def planted(name: str, rows: list[dict]) -> list[tuple[str, str, dict, dict | None, dict]]:
    """(kind, what is wrong, inputs, units, the row it was made from) for one model."""
    out = [("fine", f"held-out row {i}", rows[i], None, rows[i]) for i in range(4)]
    r = rows[4:]

    def add(kind, text, i, changed, units=None):
        out.append((kind, text, changed, units, r[i]))

    if name == "regression":
        # scikit-learn's version of this dataset is scaled, so raw values are a unit mistake.
        add("wrong unit", "age in years (59)", 0, {**r[0], "age": 59})
        add("wrong unit", "bmi in kg/m2 (32.1)", 1, {**r[1], "bmi": 32.1})
        add("wrong unit", "all ten on the raw clinical scale", 2, dict(zip(
            r[2], [59, 2, 32.1, 101, 157, 93.2, 38, 4, 4.8598, 87])))
        add("wrong unit", "bmi ten times too small", 3, {**r[3], "bmi": r[3]["bmi"] / 10})
        add("swapped columns", "bmi and bp", 4, swap(r[4], "bmi", "bp"))
        add("swapped columns", "s3 and s4", 5, swap(r[5], "s3", "s4"))
        add("swapped columns", "s1 and s5", 6, swap(r[6], "s1", "s5"))
        add("unseen category", "sex coded 1", 7, {**r[7], "sex": 1})
        add("unseen category", "sex coded 0", 8, {**r[8], "sex": 0})
        add("impossible value", "bp of a million", 9, {**r[9], "bp": 1e6})
        add("missing column", "no bmi", 10, drop(r[10], "bmi"))
    elif name == "classification":
        add("wrong unit", "mean radius ten times too small", 0,
            {**r[0], "mean radius": r[0]["mean radius"] / 10})
        add("wrong unit", "both areas 100 times too large", 1,
            {**r[1], "mean area": r[1]["mean area"] * 100, "worst area": r[1]["worst area"] * 100})
        add("wrong unit", "worst radius as a diameter", 2,
            {**r[2], "worst radius": r[2]["worst radius"] * 2})
        add("wrong unit", "smoothness error ten times too large", 3,
            {**r[3], "smoothness error": r[3]["smoothness error"] * 10})
        add("swapped columns", "mean radius and mean texture", 4,
            swap(r[4], "mean radius", "mean texture"))
        add("swapped columns", "mean perimeter and mean area", 5,
            swap(r[5], "mean perimeter", "mean area"))
        add("swapped columns", "worst smoothness and worst symmetry", 6,
            swap(r[6], "worst smoothness", "worst symmetry"))
        add("impossible value", "mean radius of -12", 7, {**r[7], "mean radius": -12})
        add("impossible value", "worst area of 0", 8, {**r[8], "worst area": 0})
        add("missing column", "no worst concave points", 9, drop(r[9], "worst concave points"))
    else:
        out = [(k, t, i, KM_KG, b) for k, t, i, _, b in out]
        add("wrong unit", "distance in metres, and says so", 0,
            {**r[0], "distance": r[0]["distance"] * 1000}, {**KM_KG, "distance": "m"})
        add("wrong unit", "distance in miles, and says so", 1,
            {**r[1], "distance": r[1]["distance"] / 1.609}, {**KM_KG, "distance": "miles"})
        add("wrong unit", "distance in miles, called km", 2,
            {**r[2], "distance": r[2]["distance"] / 1.609}, KM_KG)
        add("wrong unit", "weight in grams, unit not given", 3,
            {**r[3], "weight": r[3]["weight"] * 1000}, {"distance": "km"})
        add("swapped columns", "distance and weight", 4, swap(r[4], "distance", "weight"), KM_KG)
        add("unseen category", "vehicle 'drone'", 5, {**r[5], "vehicle": "drone"}, KM_KG)
        add("unseen category", "vehicle 'Van'", 6, {**r[6], "vehicle": "Van"}, KM_KG)
        add("impossible value", "distance of -5", 7, {**r[7], "distance": -5.0}, KM_KG)
        add("impossible value", "minus 2 stops", 8, {**r[8], "stops": -2}, KM_KG)
        add("missing column", "no vehicle", 9, drop(r[9], "vehicle"), KM_KG)
        add("missing column", "no distance", 10, drop(r[10], "distance"), {"weight": "kg"})
    return out


# ------------------------------------------------------- the two ways to ask ---


def ask_bare(port: int, row: dict) -> float | None:
    """What `gradflo deploy --mode realtime` answers, or None if it refuses."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/invocations",
        data=json.dumps({"dataframe_records": [row]}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with local.LOCAL.open(request, timeout=30) as response:
            return float(json.load(response)["predictions"][0])
    except urllib.error.HTTPError:
        return None


def fresh_coverage(model, load_data, seeds: int = 20) -> dict:
    """Coverage on rows that neither trained the model nor calibrated the range.

    For each seed: train on 60% of the data, calibrate on 20%, count on 20%.
    """
    from sklearn.base import clone
    covered, widths = [], []
    for seed in range(seeds):
        X, X_rest, y, y_rest = load_data(test_size=0.4, seed=seed)
        fitted, half = clone(model).fit(X, y), len(X_rest) // 2
        if hasattr(fitted, "predict_proba"):
            p = fitted.predict_proba(X_rest)
            scores = 1 - p[np.arange(len(p)), [list(fitted.classes_).index(v) for v in y_rest]]
            lowest = 1 - p.max(1)
            cut = ts.conformal_quantile(scores[:half])
            inside = 1 - p[half:] <= cut
            widths += list(np.where(inside.any(1), inside.sum(1), p.shape[1]))
        else:
            scores = np.abs(np.asarray(y_rest) - fitted.predict(X_rest))
            lowest = np.zeros(len(scores))
            cut = ts.conformal_quantile(scores[:half])
            widths.append(2 * cut)
        covered.append(np.mean((scores[half:] <= cut) | (lowest[half:] > cut)))
    return {"coverage": float(np.mean(covered)), "worst_seed": float(np.min(covered)),
            "best_seed": float(np.max(covered)), "size": float(np.mean(widths))}


def import_script(path: Path):
    spec = importlib.util.spec_from_file_location("comparison_" + path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_project(name: str, root: Path) -> str:
    """Create a project, train its model against a gradflo MLflow server, return the run ID."""
    if name == "deliveries":
        shutil.copytree(HERE / "made_up_deliveries", root, ignore=scaffold.SKIP)
        (root / "pyproject.toml").write_text("", encoding="utf-8")
    else:
        scaffold.create(root, scaffold.TEMPLATES[name], git=False)
    env = local.child_env() | {"MLFLOW_DISABLE_TELEMETRY": "true"}
    env.pop("MLFLOW_TRACKING_URI", None)
    server, uri, _ = local.start_mlflow(root / ".gradflo", 5401, env, root)
    try:
        done = subprocess.run([sys.executable, "train.py"], cwd=root, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", env=env | {"MLFLOW_TRACKING_URI": uri}, check=True)
        return re.search(r"MLflow run: (\w{32})", done.stdout).group(1)
    finally:
        local.stop(server)


def compare(name: str, root: Path, python: str) -> dict:
    run_id = make_project(name, root)
    load_data = import_script(root / "train.py").load_data
    _, X_test, _, y_test = load_data()
    rows = json.loads(X_test.to_json(orient="records", double_precision=15))
    calls = planted(name, rows)

    def arguments(row, units):
        return {"inputs": row} | ({"units": units} if units else {})

    units = KM_KG if name == "deliveries" else None
    answers = call_tools(python, run_id, root, [
        *(("predict", arguments(i, u)) for _, _, i, u, _ in calls),
        *(("predict", arguments(row, units)) for row in rows)])["results"]
    tool, held_out = answers[:len(calls)], answers[len(calls):]

    # The bare endpoint reads the model files through no server, by their path.
    folder = next((root / ".gradflo" / "artifacts").glob("*/models/m-*/artifacts"))
    spec = deploy.DeploySpec(run=str(folder), mode="realtime", port=local.free_port(5501))
    endpoint = deploy.start_local_server(spec)
    try:
        lines = [{"model": name, "kind": kind, "what": what, "bare": ask_bare(spec.port, row),
                  "right": ask_bare(spec.port, original), "tool": t["content"]["status"],
                  "says": (t["content"].get("problems") or t["content"].get("warnings") or [""])[0]}
                 for (kind, what, row, _, original), t in zip(calls, tool)]
    finally:
        deploy.stop_local_server(endpoint)
    statuses = Counter(a["content"]["status"] for a in held_out)
    import mlflow
    return {"lines": lines, "held_out": dict(statuses), "rows": len(rows),
            "coverage": fresh_coverage(mlflow.sklearn.load_model(str(folder)), load_data)}


def report(results: dict[str, dict]) -> str:
    out, lines = [], [line for r in results.values() for line in r["lines"]]
    out.append(f"{'model':<15}{'planted':<18}{'what':<38}{'bare endpoint':<15}{'without the':<13}"
               f"tool\n{'':<71}{'answers':<15}mistake")
    for x in lines:
        bare = "refuses" if x["bare"] is None else f"{x['bare']:.4g}"
        right = "" if x["kind"] == "fine" else f"{x['right']:.4g}"
        verdict = {"answered": "answers", "answered_with_warnings": "warns"}.get(x["tool"], "refuses")
        out.append(f"{x['model']:<15}{x['kind']:<18}{x['what']:<38}{bare:<15}{right:<13}{verdict}")
    out += ["", f"{'planted':<18}{'calls':>6}{'bare answers':>14}{'tool refuses':>14}"
                f"{'tool warns':>12}{'tool misses':>13}"]
    for kind in [*dict.fromkeys(x["kind"] for x in lines if x["kind"] != "fine"), "all mistakes",
                 "fine"]:
        these = [x for x in lines if x["kind"] == kind
                 or (kind == "all mistakes" and x["kind"] != "fine")]
        n = Counter(x["tool"] for x in these)
        out.append(f"{kind:<18}{len(these):>6}{sum(x['bare'] is not None for x in these):>14}"
                   f"{n['refused']:>14}{n['answered_with_warnings']:>12}{n['answered']:>13}"
                   + ("  (answers, as it should)" if kind == "fine" else ""))
    out += ["", "Every held-out row sent as a good call:"]
    for name, r in results.items():
        h = r["held_out"]
        out.append(f"  {name:<15}{r['rows']:>4} rows, {h.get('refused', 0)} refused, "
                   f"{h.get('answered_with_warnings', 0)} answered with a warning")
    out += ["", f"Coverage of the {ts.LEVEL:.0%} range on fresh rows (20 seeds, trained again each "
                "time):"]
    for name, r in results.items():
        c = r["coverage"]
        size = (f"average set of {c['size']:.2f} classes" if name == "classification"
                else f"average width {c['size']:.0f}")
        out.append(f"  {name:<15}{c['coverage']:.1%} on average, {c['worst_seed']:.0%} to "
                   f"{c['best_seed']:.0%} by seed, {size}")
    return "\n".join(out)


def run_all(names=("regression", "classification", "deliveries")) -> dict[str, dict]:
    python = python_with_mcp()
    if python is None:
        sys.exit("No Python on PATH has the `mcp` package, and the comparison uses its client.")
    with tempfile.TemporaryDirectory(prefix="gradflo-tools-", ignore_cleanup_errors=True) as tmp:
        return {name: compare(name, Path(tmp) / name, python) for name in names}


if __name__ == "__main__":
    print(report(run_all()))
