"""The feature store's queries, run by DuckDB inside the project's own environment.

A *group* is one table of features: a key (the plane, the customer), a time (when
the value became known) and the feature columns. This module reads groups, joins
them to rows by date, and replays a calculation to catch wrong dates. What is
approved, and the commands, are in features.py.

Every connection is locked down before any project SQL runs: it can read the files
listed in features/features.toml and nothing else. It cannot write or go online.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

CUTOFFS = (0.2, 0.4, 0.6, 0.8, 0.95)  # where in the data the date check looks


class FeatureError(Exception):
    """A problem the user can fix; shown as one line."""


@dataclass(frozen=True)
class File:
    name: str
    path: Path
    time: str | None = None  # when each row became known


@dataclass(frozen=True)
class Group:
    name: str
    key: tuple[str, ...]
    time: str
    columns: tuple[str, ...]
    file: str | None = None  # a ready-made table: the name of a file ...
    sql: str | None = None   # ... or the query that calculates it
    written: str | None = None
    max_age_hours: float | None = None
    uses: tuple[str, ...] = field(default=())  # the files the query reads


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def text(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def reader(path: Path) -> str:
    kind = {".parquet": "read_parquet", ".csv": "read_csv"}.get(path.suffix.lower())
    if kind is None:
        raise FeatureError(f"{path.name} is not a Parquet or CSV file.")
    if not path.is_file():
        raise FeatureError(f"The file {path} is missing.")
    return f"{kind}({text(path.as_posix())})"


def connect(files: dict[str, File], *, cutoff: str | None = None, copy: bool = False):
    """A locked-down connection with one view per file, named after it.

    With `copy`, the files are read into memory first and no file can be opened
    afterwards, so a query cannot go round the `cutoff`.
    """
    import duckdb  # imported here so that `import gradflo.features` stays quick

    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")  # a time without a zone counts as UTC
    if not copy and files:
        paths = ", ".join(text(f.path.as_posix()) for f in files.values())
        con.execute(f"SET allowed_paths = [{paths}]")
    for f in files.values():
        where = (f" WHERE {q(f.time)}::TIMESTAMPTZ <= {text(cutoff)}::TIMESTAMPTZ"
                 if cutoff and f.time else "")
        kind = "TABLE" if copy else "VIEW"
        run(con, f"CREATE {kind} {q(f.name)} AS SELECT * FROM {reader(f.path)}{where}", f.name)
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def run(con, sql: str, what: str):
    import duckdb

    try:
        return con.execute(sql)
    except duckdb.Error as exc:
        raise FeatureError(f"{what}: {str(exc).splitlines()[0]}") from exc


def check_sql(con, name: str, sql: str) -> tuple[str, ...]:
    """The tables a query reads. Anything but a single SELECT is refused."""
    import duckdb

    try:
        statements = con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise FeatureError(f"{name}: write one SELECT, and nothing else, in its SQL file.")
        # DuckDB's own get_table_names also works out types, without knowing the tables,
        # and so refuses good queries: windows over an INTERVAL, or joins with USING.
        tree = json.loads(con.execute("SELECT json_serialize_sql(?::VARCHAR)", [sql]).fetchone()[0])
    except duckdb.Error as exc:
        raise FeatureError(f"{name}: {str(exc).splitlines()[0]}") from exc
    if tree["error"]:
        raise FeatureError(f"{name}: {tree['error_message']}")
    return tuple(sorted(_tables(tree["statements"], frozenset())))


def _tables(node, named: frozenset[str]) -> set[str]:
    """The tables in a parsed query, leaving out the ones it makes itself in WITH."""
    if isinstance(node, list):
        return set().union(*(_tables(part, named) for part in node))
    if not isinstance(node, dict):
        return set()
    found: set[str] = set()
    for part in (node.get("cte_map") or {}).get("map", []):
        itself = part["key"].lower()
        # A WITH query sees the ones before it. It sees itself only if it is recursive:
        # in `WITH orders AS (SELECT * FROM orders)` the second one is the real table.
        query = part["value"]["query_node"]
        recursive = query["type"] == "RECURSIVE_CTE_NODE"
        found |= _tables(query, named | {itself} if recursive else named)
        named |= {itself}
    if node.get("type") == "BASE_TABLE" and (
            node["schema_name"] or node["table_name"].lower() not in named):
        found.add(node["table_name"])
    return found.union(*(_tables(v, named) for k, v in node.items() if k != "cte_map"))


def relation(group: Group) -> str:
    if group.sql is None:
        return q(group.file)
    return "(" + group.sql.strip().rstrip(";") + "\n)"


def read_group(con, group: Group, table: str = "g") -> None:
    """Put a group in a temporary table: its key, _time, _written and features."""
    written = f"{q(group.written)}::TIMESTAMPTZ" if group.written else "NULL::TIMESTAMPTZ"
    columns = ", ".join(map(q, group.key + group.columns))
    needed = group.key + (group.time,) + ((group.written,) if group.written else ())
    run(con, f"CREATE OR REPLACE TEMP TABLE {q(table)} AS SELECT {columns}, "
              f"{q(group.time)}::TIMESTAMPTZ AS _time, {written} AS _written "
              f"FROM {relation(group)} WHERE "
              + " AND ".join(f"{q(c)} IS NOT NULL" for c in needed), group.name)
    keys = ", ".join(map(q, group.key))
    values = ", ".join(map(q, group.columns))
    clash = con.execute(
        f"SELECT {keys}, _time FROM {q(table)} GROUP BY {keys}, _time, _written "
        f"HAVING count(DISTINCT ({values},)) > 1 LIMIT 1").fetchall()
    if clash:
        clash = clash[0]
        where = ", ".join(f"{k} {v}" for k, v in zip(group.key, clash))
        raise FeatureError(
            f"{group.name}: two rows for {where} at {clash[-1]:%Y-%m-%d %H:%M} have different "
            "values, so which one a model gets would be chance. Keep one row per key and time.")


def join(con, rows, groups: list[tuple[Group, tuple[str, ...]]]):
    """Each wanted feature as it stood at each row's `_time`, in the order of the rows.

    `rows` has the keys and a `_time`. A value counts only once it was known, and
    once it was written where the group says when that was. `max_age_hours` is how
    old a value may be, and the limit itself still counts.
    """
    con.register("rows_in", rows)
    con.execute("CREATE OR REPLACE TEMP TABLE r AS SELECT row_number() OVER () AS _i, "
                "* REPLACE (_time::TIMESTAMPTZ AS _time) FROM rows_in")
    out, joins = [], []
    for n, (group, wanted) in enumerate(groups):
        read_group(con, group)
        kinds = {row[0]: row[1] for row in con.execute("DESCRIBE g").fetchall()}
        same = " AND ".join(f"r.{q(k)} = g.{q(k)}" for k in group.key)
        young = ("true" if group.max_age_hours is None else
                 f"g._time >= r._time - to_microseconds({round(group.max_age_hours * 3.6e9)})")
        if group.written:
            # The newest row that had been written by then. A plain as-of join would
            # pick the newest row first and lose the value if that one came late.
            pick = ", ".join(f"arg_max_null(g.{q(c)}, (g._time, g._written)) AS {q(c)}"
                             for c in wanted)
            body = (f"SELECT r._i, {pick} FROM r JOIN g ON {same} AND g._time <= r._time "
                    f"AND {young} AND g._written <= r._time GROUP BY r._i")
        else:
            pick = ", ".join(f"CASE WHEN {young} THEN g.{q(c)} END AS {q(c)}" for c in wanted)
            body = (f"SELECT r._i, {pick} FROM r ASOF LEFT JOIN g "
                    f"ON {same} AND r._time >= g._time")
        run(con, f"CREATE OR REPLACE TEMP TABLE j{n} AS {body}", group.name)
        # Numbers come back as floats, so that an empty value is an ordinary NaN.
        out += [f"j{n}.{q(c)}::DOUBLE AS {q(c)}" if is_number(kinds[c]) else f"j{n}.{q(c)}"
                for c in wanted]
        joins.append(f"LEFT JOIN j{n} USING (_i)")
    return con.execute(f"SELECT {', '.join(out)} FROM r {' '.join(joins)} ORDER BY _i").df()


def is_number(kind: str) -> bool:
    return kind.startswith(("DECIMAL", "FLOAT", "DOUBLE")) or kind.endswith("INT") or (
        kind.endswith("INTEGER"))


def date_check(files: dict[str, File], group: Group) -> tuple[int, str | None]:
    """Run a calculation again without the rows that came later.

    Returns how many values were compared, and what is wrong (None if nothing).
    A value stamped before the cut-off must not change when the rows after it
    disappear. If it does, it was using the future.
    """
    used = {n: files[n] for n in group.uses}
    con = connect(used, copy=True)
    read_group(con, group, "full_run")
    times = " UNION ALL ".join(f"SELECT {q(f.time)}::TIMESTAMPTZ AS t FROM {q(f.name)}"
                               for f in used.values() if f.time)
    cutoffs = con.execute(f"SELECT quantile_disc(t, {list(CUTOFFS)}) FROM ({times})").fetchall()[0][0]
    keys = ", ".join(map(q, group.key + ("_time",) + (("_written",) if group.written else ())))
    compared = 0
    for cutoff in dict.fromkeys(cutoffs or ()):
        replay = connect(used, cutoff=cutoff.isoformat(), copy=True)
        read_group(replay, group, "cut_run")
        con.register("cut_in", replay.sql("SELECT * FROM cut_run").to_arrow_table())
        differs = " OR ".join([*(_differs(con, c) for c in group.columns),
                               "a._here IS NULL", "b._here IS NULL"])
        n, bad, first = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {differs}), "
            f"min(_time) FILTER (WHERE {differs}) "
            f"FROM (SELECT *, 1 AS _here FROM full_run WHERE _time <= ?) a FULL JOIN "
            f"(SELECT *, 1 AS _here FROM cut_in WHERE _time <= ?) b USING ({keys})",
            [cutoff, cutoff]).fetchall()[0]
        compared += n
        con.unregister("cut_in")
        if bad:
            return compared, (
                f"uses the future: {bad} of {n} values dated up to {cutoff:%Y-%m-%d %H:%M} change "
                f"when later rows are left out. The first is dated {first:%Y-%m-%d %H:%M}. "
                f"Set {group.time} to when the value was really known.")
    return compared, None


def _differs(con, column: str) -> str:
    a, b = f"a.{q(column)}", f"b.{q(column)}"
    kind = con.execute(f"SELECT typeof({q(column)}) FROM full_run LIMIT 1").fetchall()
    if kind and kind[0][0] in ("DOUBLE", "FLOAT"):  # adding up in another order moves the last digits
        return (f"({a} IS NULL) <> ({b} IS NULL) OR abs({a} - {b}) > "
                f"1e-9 * greatest(1, abs({a}), abs({b}))")
    return f"{a} IS DISTINCT FROM {b}"


def summary(con, group: Group) -> dict:
    """What a person needs to judge a group: its size, its dates and each feature."""
    read_group(con, group)
    n, first, last = con.execute(
        "SELECT count(*), strftime(min(_time), '%Y-%m-%d'), strftime(max(_time), '%Y-%m-%d') "
        "FROM g").fetchall()[0]
    features = []
    for column in group.columns:
        kind, empty, low, high = con.execute(
            f"SELECT any_value(typeof({q(column)})), count(*) - count({q(column)}), "
            f"min({q(column)}), max({q(column)}) FROM g").fetchall()[0]
        features.append({"name": column, "type": (kind or "").lower(),
                         "empty": empty / n if n else 1.0, "min": show(low), "max": show(high)})
    return {"rows": n, "first": first, "last": last, "features": features}


def preview(con, group: Group, limit: int = 20) -> dict:
    """The newest rows of a group, as text."""
    read_group(con, group)
    columns = group.key + group.columns
    found = con.execute(f"SELECT {', '.join(map(q, group.key))}, strftime(_time, '%Y-%m-%d %H:%M'), "
                        f"{', '.join(map(q, group.columns))} FROM g "
                        f"ORDER BY _time DESC, {', '.join(map(q, group.key))} LIMIT {int(limit)}").fetchall()
    return {"columns": [*group.key, f"{group.time} (UTC)", *columns[len(group.key):]],
            "rows": [[show(v) for v in row] for row in found]}


def show(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1e4 else f"{value:,.0f}"
    return str(value)[:80]
