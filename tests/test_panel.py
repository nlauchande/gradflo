"""Tests for the control panel (`gradflo start --panel`): who may use it, what it
reports, and a model deployed and stopped through it for real."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import mlflow
import pytest

from gradflo import cli, duckdb_ui, local, panel, scaffold

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOKEN = "test-token"


class FakeProc:
    def poll(self):
        return None


@pytest.fixture
def served(tmp_path, trained, monkeypatch):
    """A running panel over the `trained` store: (panel, base URL, run)."""
    uri, run_id, _ = trained
    model_id = mlflow.get_run(run_id).outputs.model_outputs[-1].model_id
    run = {"run_id": run_id, "name": "ridge", "model_id": model_id}
    # The test store is a file, not a server, so the run list is supplied.
    monkeypatch.setattr(panel, "recent_runs", lambda *a, **k: [run])
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    p = panel.Panel(
        root=tmp_path, state=tmp_path / ".gradflo", token=TOKEN, env=os.environ.copy(),
        tracking_uri=uri,
        services=[{"name": "JupyterLab", "url": "http://127.0.0.1:1/lab?token=x",
                   "proc": FakeProc(), "note": ""},
                  {"name": "MLflow", "url": "https://mlflow.example.com", "proc": None,
                   "note": ""}])
    url = p.start(0)
    try:
        yield p, url.split("/?")[0], run
    finally:
        local.stop_processes(*p.close())


def request(base, path, body=None, token=TOKEN, host=None):
    req = urllib.request.Request(
        base + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    if token:
        req.add_header("X-Gradflo-Token", token)
    if host:
        req.add_header("Host", host)
    try:
        with LOCAL.open(req, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_start_has_a_panel_flag():
    assert cli.build_parser().parse_args(["start"]).panel is False
    assert cli.build_parser().parse_args(["start", "--panel"]).panel is True


def test_page_needs_the_token(served):
    _, base, _ = served
    assert request(base, "/", token=None)[0] == 403
    assert request(base, "/?token=wrong", token=None)[0] == 403
    status, body = request(base, f"/?token={TOKEN}", token=None)
    assert status == 200 and b"gradflo" in body


def test_api_needs_the_token_and_a_local_host_name(served):
    p, base, _ = served
    assert request(base, "/api/status", token=None)[0] == 403
    assert request(base, "/api/stop", {}, token="wrong")[0] == 403
    # A website that points its own name at 127.0.0.1 is refused, token or not.
    assert request(base, "/api/stop", {}, host=f"evil.example:{p.port}")[0] == 403
    assert not p.stop_requested.is_set()


def test_status_lists_services_and_runs(served):
    _, base, run = served
    status, body = request(base, "/api/status")
    data = json.loads(body)
    assert status == 200
    assert [(s["name"], s["state"]) for s in data["services"]] == [
        ("JupyterLab", "running"), ("MLflow", "remote")]
    assert data["runs"] == [run] and data["deployments"] == []


def test_stop_asks_gradflo_to_shut_down(served):
    p, base, _ = served
    assert request(base, "/api/stop", {})[0] == 200
    assert p.stop_requested.is_set()
    assert json.loads(request(base, "/api/status")[1])["stopping"] is True


def test_deploy_rejects_anything_but_a_run_and_its_model(served):
    p, base, run = served
    bad = {"run_id": run["run_id"], "model_id": "models:/x; rm -rf ~"}
    assert request(base, "/api/deploy", bad)[0] == 400
    assert request(base, "/api/deployments/stop", {"id": "nope"})[0] == 404
    assert p.deployments == {}


def test_deploy_serves_the_model_and_stop_ends_it(served, trained):
    p, base, run = served
    _, _, X = trained
    status, body = request(base, "/api/deploy", {**run, "run_name": run["name"]})
    dep = json.loads(body)
    assert status == 200 and dep["state"] == "starting"
    # Asking again while it runs does not start a second server.
    assert json.loads(request(base, "/api/deploy", run)[1])["id"] == dep["id"]

    deadline = time.monotonic() + 120
    while dep["state"] == "starting" and time.monotonic() < deadline:
        time.sleep(0.5)
        dep = json.loads(request(base, "/api/status")[1])["deployments"][0]
    assert dep["state"] == "running", dep.get("error")

    payload = {"dataframe_split": X.head(2).to_dict(orient="split")}
    payload["dataframe_split"].pop("index")
    req = urllib.request.Request(dep["endpoint"], data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with LOCAL.open(req, timeout=30) as response:
        assert len(json.load(response)["predictions"]) == 2

    proc = p.deployments[dep["id"]]["proc"]
    assert request(base, "/api/deployments/stop", {"id": dep["id"]})[0] == 200
    assert proc.poll() is not None
    assert json.loads(request(base, "/api/status")[1])["deployments"] == []


# -------------------------------------------------------------- features ---


def add_features(root):
    for name in ("features", "tables"):
        shutil.copytree(scaffold.TEMPLATE_FILES / "feature-store" / name, root / name)


def test_features_need_the_token_and_may_be_missing(served):
    _, base, _ = served
    assert request(base, "/api/features", token=None)[0] == 403
    assert request(base, "/api/duckdb/open", {}, token=None)[0] == 403
    assert json.loads(request(base, "/api/status")[1])["features_stamp"] is None
    assert json.loads(request(base, "/api/features")[1])["groups"] == []


def test_features_show_their_values_and_who_approved_them(served):
    p, base, _ = served
    add_features(p.root)
    stamp = json.loads(request(base, "/api/status")[1])["features_stamp"]
    data = json.loads(request(base, "/api/features")[1])
    group = data["groups"][0]
    assert (group["name"], group["state"], group["dates"]) == (
        "airport_recent", "approved", "checked")
    assert group["features"][0]["name"] == "airport_delay_3h" and group["by"]
    assert group["preview"]["rows"][0] == ["LGA", "2014-01-01 03:00", "4.125", "8"]

    # An edit shows up, and says that the approval no longer holds.
    query = p.root / "features" / "airport_recent.sql"
    query.write_text(query.read_text().replace("INTERVAL 3 HOUR", "INTERVAL 2 HOUR"))
    assert json.loads(request(base, "/api/status")[1])["features_stamp"] != stamp
    assert json.loads(request(base, "/api/features")[1])["groups"][0]["state"] == "changed"

    query.unlink()
    assert "airport_recent.sql is missing" in json.loads(request(base, "/api/features")[1])["error"]


def test_duckdb_ui_sees_files_and_features_from_any_connection(tmp_path):
    add_features(tmp_path)
    con, project = duckdb_ui.open_project(tmp_path)
    other = con.cursor()
    other.execute("ATTACH ':memory:' AS elsewhere; USE elsewhere")  # as the UI does for itself
    for schema, names in (("files", project.files), ("features", project.groups)):
        for name in names:
            count = other.execute(f"SELECT count(*) FROM memory.{schema}.{name}").fetchall()[0][0]
            assert count > 1000


@pytest.mark.skipif("GRADFLO_TEST_DUCKDB_UI" not in os.environ,
                    reason="set GRADFLO_TEST_DUCKDB_UI=1; it needs the internet")
def test_duckdb_ui_opens_locked_and_closes(served):
    p, base, _ = served
    add_features(p.root)
    (p.root / "secret.csv").write_text("word\nhush\n")
    assert request(base, "/api/duckdb/open", {})[0] == 200
    deadline = time.monotonic() + 90
    while (ui := json.loads(request(base, "/api/status")[1])["duckdb"])["state"] == "starting":
        assert time.monotonic() < deadline
        time.sleep(0.5)
    assert ui["state"] == "running", ui.get("error")

    def ask(sql, origin=ui["url"].rstrip("/")):
        req = urllib.request.Request(ui["url"] + "ddb/run", data=sql.encode(),
                                     headers={"Origin": origin})
        try:
            with LOCAL.open(req, timeout=30) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    with LOCAL.open(ui["url"], timeout=30) as page:
        assert b"<html" in page.read().lower()
    # The features are there, and another website cannot ask for them.
    status, body = ask("SELECT 'plane ' || max(plane_last_arr_delay)::INT AS worst "
                       "FROM features.plane_last_arrival")
    assert status == 200 and b"plane 915" in body, body[:300]
    assert ask("SELECT 1", origin="https://example.com")[0] == 401
    # Nothing else can be read, written or switched back on.
    assert b"hush" not in ask(f"SELECT * FROM read_csv('{(p.root / 'secret.csv').as_posix()}')")[1]
    ask(f"COPY (SELECT 1) TO '{(p.root / 'out.csv').as_posix()}'")
    assert not (p.root / "out.csv").exists()
    assert b"locked" in ask("SET enable_external_access = true")[1]

    assert request(base, "/api/duckdb/close", {})[0] == 200
    assert json.loads(request(base, "/api/status")[1])["duckdb"] is None
    with pytest.raises(OSError):
        LOCAL.open(ui["url"], timeout=3)


# ------------------------------------------------------------------ page ---

ROOT = Path(__file__).parents[1]
DOCS = "https://nlauchande.github.io/gradflo/docs/"


def test_page_has_the_colours_of_the_website():
    """The page carries its own copy, since it has to work without the internet."""
    def colours(text):
        light, dark = re.findall(r":root \{(.*?)\}", text, re.DOTALL)[:2]
        return [dict(re.findall(r"(--[\w-]+): ([^;]+);", block)) for block in (light, dark)]

    page = colours(panel.PAGE.read_text(encoding="utf-8"))
    website = colours((ROOT / "website" / "style.css").read_text(encoding="utf-8"))
    for ours, theirs in zip(page, website, strict=True):
        assert theirs and {name: ours.get(name) for name in theirs} == theirs


def test_page_links_to_documentation_that_exists():
    text = panel.PAGE.read_text(encoding="utf-8")
    assert f'href="{DOCS}"' in text
    linked = re.findall(re.escape(DOCS) + r"([\w/-]+)\.html", text)
    linked += re.findall(r'DOCS \+ "([\w/-]+)\.html', text)
    assert len(linked) == 2
    for name in linked:
        assert (ROOT / "docs" / f"{name}.md").is_file(), name
