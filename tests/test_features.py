"""The feature store: the mistakes it has to catch, what it refuses, and its commands.

The flights are the template's own real data. The small tables are made by hand,
so that the right answer can be read off the page.
"""

from __future__ import annotations

import os
import shutil

import duckdb
import mlflow
import numpy as np
import pandas as pd
import pytest

from gradflo import cli, features, scaffold, store
from gradflo.features import FeatureError, load

TEMPLATE = scaffold.TEMPLATE_FILES / "feature-store"
LIST = "flight_delay_v1"


@pytest.fixture
def flights(tmp_path, monkeypatch):
    """A copy of the template, as `gradflo new` makes it."""
    root = tmp_path / "flights"
    shutil.copytree(TEMPLATE, root)
    (root / "pyproject.toml").write_text("[project]\n")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """A tiny project: one customer's balance, and when each row was written."""
    root = tmp_path / "shop"
    (root / "data").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\n")
    day = pd.Timestamp
    pd.DataFrame({
        "customer_id": [1, 1, 1],
        "day": [day("2026-03-01"), day("2026-03-02"), day("2026-03-06")],
        "created_at": [day("2026-03-01"), day("2026-03-06"), day("2026-03-06")],
        "balance": [10.0, 20.0, 60.0]}).to_parquet(root / "data" / "balances.parquet")
    pd.DataFrame({"customer_id": [1, 1], "asked_at": [day("2026-03-07"), day("2026-03-03")],
                  "paid": [0, 1]}).to_parquet(root / "data" / "loans.parquet")
    monkeypatch.chdir(root)
    return root


def gradflo(*args) -> int:
    return cli.main(["features", *args])


def approve(monkeypatch, answer="yes") -> int:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    return gradflo("approve")


def edit(root, old, new):
    path = root / "features" / "features.toml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def add_query(root, name, sql):
    (root / "features" / f"{name}.sql").write_text(sql, encoding="utf-8")


def by_date(rows, table, key, time, column, hours):
    """The same answer from a plain query, written out by hand for the test."""
    return duckdb.sql(f"""
        SELECT (SELECT arg_max(t.{column}, t.{time}) FROM table_ t
                WHERE t.{key} = r.{key} AND t.{time} <= r.predict_at
                  AND t.{time} >= r.predict_at - INTERVAL {hours} HOUR) AS v
        FROM rows_ r ORDER BY r.n""".replace("table_", table).replace("rows_", rows)).df()["v"]


# ------------------------------------------------------ the right values ---


def test_values_match_a_plain_query_and_keep_the_callers_rows(flights):
    mine = pd.read_parquet("tables/flights.parquet").sample(400, random_state=1)
    out = load(LIST, rows=mine)
    pd.testing.assert_frame_equal(out[mine.columns], mine)  # same rows, order and index

    asked = mine.assign(n=range(len(mine)))
    duckdb.register("asked", asked)
    for column, table, key, time, source, hours in [
            ("plane_last_arr_delay", "arrivals", "tailnum", "landed_at", "arr_delay", 48),
            ("humid", "weather", "origin", "measured_at", "humid", 6)]:
        plain = by_date("asked", f"'tables/{table}.parquet'", key, time, source, hours)
        np.testing.assert_allclose(out[column].to_numpy(float), plain.to_numpy(float))
        assert 0 < out[column].notna().mean() <= 1


def test_a_value_from_after_the_prediction_never_gets_in(flights, monkeypatch):
    # Whether a flight lands late is only known hours after the prediction.
    add_query(flights, "own_delay", "SELECT flight_id, predict_at + INTERVAL 3 HOUR AS known_at, "
                                    "late AS own_late FROM flights")
    with (flights / "features" / "features.toml").open("a", encoding="utf-8") as file:
        file.write('\n[features.own_delay]\nsql = "features/own_delay.sql"\nkey = "flight_id"\n'
                   'time = "known_at"\ncolumns = ["own_late"]\n'
                   '\n[lists.own]\nrows = "flights"\ntime = "predict_at"\n'
                   'features = ["own_late"]\n')
    approve(monkeypatch)
    table = load("own")
    assert len(table) > 100_000 and table["own_late"].isna().all()


def late_shop(shop, monkeypatch, written=True):
    gradflo("draft", "--rows", "data/loans.parquet")
    if not written:
        edit(shop, 'written = "created_at"\n', "")
    assert approve(monkeypatch) == 0
    return load("loans_v1")["balance"].tolist()


def test_a_value_written_late_is_not_seen_early(shop, monkeypatch):
    # On 3 March the row dated the 2nd had not been written, so the answer is the
    # one before it. The second row of the list is the earlier date: order is kept.
    assert late_shop(shop, monkeypatch) == [60.0, 10.0]


def test_without_a_written_column_the_late_value_shows(shop, monkeypatch):
    assert late_shop(shop, monkeypatch, written=False) == [60.0, 20.0]


def test_max_age_includes_its_own_limit(shop, monkeypatch):
    gradflo("draft", "--rows", "data/loans.parquet")
    edit(shop, 'written = "created_at"\n', "max_age_hours = 24\n")
    approve(monkeypatch)
    assert load("loans_v1")["balance"].tolist() == [60.0, 20.0]  # both exactly 24 hours old
    edit(shop, "max_age_hours = 24", "max_age_hours = 23.9")
    approve(monkeypatch)
    assert load("loans_v1")["balance"].isna().all()


# -------------------------------------------------------- the date check ---

WHOLE_DAY = """SELECT origin, date_trunc('day', left_at) AS day, avg(dep_delay) AS day_delay
FROM departures GROUP BY ALL"""


def test_a_whole_day_stamped_at_midnight_cannot_be_approved(flights, monkeypatch, capsys):
    add_query(flights, "airport_day", WHOLE_DAY)
    gradflo("draft")
    assert approve(monkeypatch) == 1
    assert "CANNOT BE APPROVED: uses the future" in capsys.readouterr().out
    assert "airport_day" not in (flights / "features" / "approved.toml").read_text()


def test_the_same_average_dated_the_next_day_passes(flights, monkeypatch, capsys):
    add_query(flights, "airport_day", WHOLE_DAY.replace("AS day,", "+ INTERVAL 1 DAY AS day,"))
    gradflo("draft")
    assert approve(monkeypatch) == 0
    assert "dates checked" in capsys.readouterr().out


def test_a_query_cannot_open_the_file_to_dodge_the_check(flights, monkeypatch):
    path = (flights / "tables" / "departures.parquet").as_posix()
    add_query(flights, "sly", WHOLE_DAY.replace("FROM departures", f"FROM read_parquet('{path}')"))
    gradflo("draft")
    with pytest.raises(FeatureError):
        group = features.read_project().groups["sly"]
        store.date_check(features.read_project().files, group)


SPENT = """
SELECT customer_id, day,
       sum(balance) OVER (PARTITION BY customer_id ORDER BY day
                          RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND {end}) AS spent
FROM balances"""


def test_a_window_over_an_interval_is_a_query_like_any_other(shop, monkeypatch):
    assert gradflo("draft") == 0
    add_query(shop, "spent", SPENT.format(end="CURRENT ROW"))
    assert gradflo("draft") == 0
    assert approve(monkeypatch) == 0
    project = features.read_project()
    group = project.groups["spent"]
    assert group.uses == ("balances",)
    assert features._dates(project, group)[0] == "checked"
    assert [row[-1] for row in store.preview(project.connect(), group)["rows"]] == ["60", "30", "10"]


def test_a_window_that_looks_ahead_cannot_be_approved(shop, monkeypatch, capsys):
    assert gradflo("draft") == 0
    add_query(shop, "spent", SPENT.format(end="INTERVAL 5 DAY FOLLOWING"))
    assert gradflo("draft") == 0
    assert approve(monkeypatch) == 1
    assert "CANNOT BE APPROVED: uses the future" in capsys.readouterr().out


@pytest.mark.parametrize("sql, tables", [
    ("WITH a AS (SELECT * FROM x), b AS (SELECT * FROM A) SELECT * FROM b JOIN y USING (k)", "x y"),
    ("WITH x AS (SELECT * FROM x) SELECT * FROM x", "x"),
    ("WITH a AS (SELECT 1 AS k) SELECT k FROM a UNION ALL SELECT k FROM main.a", "a"),
    ("WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r, x) SELECT * FROM r", "x"),
    ("SELECT * FROM (WITH z AS (SELECT 1 AS k) SELECT * FROM z) q JOIN z USING (k)", "z"),
    ("SELECT (SELECT max(v) FROM x) FROM y WHERE k IN (SELECT k FROM \"Odd name\")",
     "Odd name,x,y"),
])
def test_the_files_a_query_reads(sql, tables):
    expected = tables.split("," if "," in tables else " ")
    assert store.check_sql(duckdb.connect(), "q", sql) == tuple(expected)


def test_the_templates_approvals_are_real(flights):
    project = features.read_project()
    assert [project.state(g) for g in project.groups.values()] == ["approved"] * 3
    for group in project.groups.values():
        assert features._dates(project, group)[0] == project.approved[group.name]["dates"]


# -------------------------------------------------------------- refusals ---


def test_changing_a_definition_takes_the_approval_away(flights):
    query = flights / "features" / "airport_recent.sql"
    query.write_text(query.read_text().replace("INTERVAL 3 HOUR", "INTERVAL 2 HOUR"))
    with pytest.raises(FeatureError, match="airport_delay_3h has changed since it was approved"):
        load(LIST)


def test_a_new_feature_is_refused_by_name(shop):
    gradflo("draft", "--rows", "data/loans.parquet")
    with pytest.raises(FeatureError, match="balance is not approved"):
        load("loans_v1")


def test_an_answer_other_than_yes_approves_nothing(shop, monkeypatch):
    gradflo("draft", "--rows", "data/loans.parquet")
    approve(monkeypatch, answer="y")
    assert not (shop / "features" / "approved.toml").exists()


def test_approval_needs_a_terminal(flights, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert gradflo("approve") == 2
    assert "in a terminal" in capsys.readouterr().err


@pytest.mark.parametrize("sql, message", [
    ("COPY (SELECT 1) TO 'x.csv'", "one SELECT"),
    ("SELECT 1 AS a; DROP TABLE departures", "one SELECT"),
    ("SELECT * FROM elsewhere", "elsewhere"),
    ("SELECT * FROM read_text('.env')", "Permission Error"),
    ("SELECT * FROM read_csv('https://example.com/x.csv')", ""),
])
def test_queries_can_only_read_the_projects_files(flights, capsys, sql, message):
    (flights / ".env").write_text("SECRET=1")
    add_query(flights, "bad", sql)
    assert gradflo("draft") == 2
    out = capsys.readouterr()
    assert message in out.err and "SECRET" not in out.err + out.out


def test_clear_messages(flights, shop, monkeypatch, capsys):
    monkeypatch.chdir(flights)
    with pytest.raises(FeatureError, match="no feature list called 'nope'"):
        load("nope")
    rows = pd.read_parquet("tables/flights.parquet").head()
    with pytest.raises(FeatureError, match="need the column tailnum"):
        load(LIST, rows=rows.drop(columns="tailnum"))
    with pytest.raises(FeatureError, match="already have a column called temp"):
        load(LIST, rows=rows.assign(temp=1))
    with pytest.raises(FeatureError, match="have no predict_at"):
        load(LIST, rows=rows.assign(predict_at=pd.NaT))
    (flights / "tables" / "weather.parquet").unlink()
    assert gradflo("list") == 2
    assert "weather.parquet is missing" in capsys.readouterr().err


def test_two_answers_for_one_moment_are_refused(shop, monkeypatch):
    twice = pd.read_parquet("data/balances.parquet")
    pd.concat([twice, twice.assign(balance=99.0)]).to_parquet("data/balances.parquet")
    gradflo("draft", "--rows", "data/loans.parquet")
    with pytest.raises(FeatureError, match="would be chance"):
        store.summary(features.read_project().connect(),
                      features.read_project().groups["balances"])


# -------------------------------------------------------------- commands ---


def test_draft_guesses_and_leaves_your_edits_alone(shop, capsys):
    assert gradflo("draft", "--rows", "data/loans.parquet") == 0
    path = shop / "features" / "features.toml"
    project = features.read_project()
    group = project.groups["balances"]
    assert (group.key, group.time, group.written, group.columns) == (
        ("customer_id",), "day", "created_at", ("balance",))
    assert project.lists["loans_v1"].features == ("balance",)
    path.write_text(path.read_text() + "\n# mine\n")
    before = path.read_text()
    assert gradflo("draft") == 0
    assert path.read_text() == before and "Nothing new" in capsys.readouterr().out


def test_a_run_records_the_features_it_used(flights, tmp_path):
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'runs.db').as_posix()}")
    try:
        with mlflow.start_run() as run:
            load(LIST)
        tags = mlflow.get_run(run.info.run_id).data.tags
    finally:
        mlflow.set_tracking_uri(before)  # other tests share this process
    assert tags["gradflo.feature_list"] == LIST and tags["gradflo.feature_store"] == "duckdb"
    assert "plane_last_arr_delay" in tags["gradflo.features"] and tags["gradflo.features_version"]


# ----------------------------------------------------------------- Feast ---


@pytest.mark.skipif("GRADFLO_TEST_FEAST" not in os.environ,
                    reason="set GRADFLO_TEST_FEAST=1; it downloads about 540 MB")
def test_feast_gives_the_same_values(flights, shop, monkeypatch):
    def both(name, rows=None):
        assert gradflo("use", "duckdb") == 0
        ours = load(name, rows=rows)
        assert gradflo("use", "feast") == 0
        return ours, load(name, rows=rows)

    monkeypatch.chdir(flights)
    ours, feasts = both(LIST, pd.read_parquet("tables/flights.parquet").sample(
        20_000, random_state=2))
    pd.testing.assert_frame_equal(ours, feasts, check_dtype=False)

    # Written late, exactly at the age limit, and a customer nobody knows.
    monkeypatch.chdir(shop)
    gradflo("draft", "--rows", "data/loans.parquet")
    edit(shop, 'written = "created_at"\n', 'written = "created_at"\nmax_age_hours = 48\n')
    approve(monkeypatch)
    ours, feasts = both("loans_v1", pd.DataFrame({
        "customer_id": [1, 1, 7, 1], "asked_at": pd.to_datetime(
            ["2026-03-08 00:00:00", "2026-03-03 00:00:00", "2026-03-07 00:00:00",
             "2026-03-03 00:00:01"])}))
    assert ours["balance"].fillna(-1).tolist() == [60.0, 10.0, -1, -1]
    pd.testing.assert_frame_equal(ours, feasts, check_dtype=False)
