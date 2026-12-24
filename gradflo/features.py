"""The feature store: one approved list of features that every model draws from.

    gradflo features draft      read your files and draft the list
    gradflo features approve    read it, and say yes
    gradflo features list       everything you have
    gradflo features use feast  join with Feast instead of DuckDB

and, in a script or a notebook:

    from gradflo.features import load
    flights = load("flight_delay_v1")                 # the training table
    mine = load("flight_delay_v1", rows=my_flights)   # your own rows and dates

`features/features.toml` says what the features are, and is yours to edit.
`features/approved.toml` says who approved which definition. `load` hands over
approved features only. On your own machine that is a guardrail and not a lock:
whoever can edit the files can edit the approvals too.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from gradflo import local, store
from gradflo.store import FeatureError, File, Group

STORES = ("duckdb", "feast")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WRITTEN = re.compile(r"creat|writ|insert|load|ingest|updat|record", re.I)
_ID = re.compile(r"(^|_)(id|key|code|no|num|number)$", re.I)
HEADER = """\
# The features of this project. `gradflo features draft` adds what it finds and
# never changes what is here. Edit it, then run `gradflo features approve`.
#
# time           the column that says when a value became known
# written        the column that says when the row was written, if there is one
# max_age_hours  how old a value may be before it no longer counts
#
# A time without a zone counts as UTC. A date without a time counts as known
# from the start of that day.

store = "duckdb"
"""


@dataclass(frozen=True)
class FeatureList:
    name: str
    rows: str
    time: str
    features: tuple[str, ...]


@dataclass(frozen=True)
class Project:
    root: Path
    store: str
    files: dict[str, File]
    groups: dict[str, Group]
    lists: dict[str, FeatureList]
    approved: dict[str, dict]

    def state(self, group: Group) -> str:
        record = self.approved.get(group.name)
        if record is None:
            return "draft"
        return "approved" if record.get("fingerprint") == self.fingerprint(group) else "changed"

    def fingerprint(self, group: Group) -> str:
        """Changes when anything that decides the values changes."""
        used = group.uses if group.sql is not None else (group.file,)
        parts = {
            "key": group.key, "time": group.time, "written": group.written,
            "max_age_hours": group.max_age_hours, "columns": group.columns, "sql": group.sql,
            "files": [[n, self._relative(self.files[n].path), self.files[n].time] for n in used],
        }
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]

    def _relative(self, path: Path) -> str:
        return (path.relative_to(self.root) if path.is_relative_to(self.root) else path).as_posix()

    def group_of(self, feature: str) -> Group | None:
        return next((g for g in self.groups.values() if feature in g.columns), None)

    def connect(self):
        return store.connect(self.files)


# ------------------------------------------------------------ the two files ---


def folder(root: Path) -> Path:
    return root / "features"


def _toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except tomllib.TOMLDecodeError as exc:
        raise FeatureError(f"{path.name} is not valid TOML: {exc}") from exc


def find_root() -> Path:
    """The nearest folder, from here upwards, that has a feature list. Otherwise the project."""
    here = Path.cwd().resolve()
    return next((f for f in (here, *here.parents) if (folder(f) / "features.toml").is_file()),
                local.project_root())


def read_project(root: Path | None = None) -> Project:
    root = (root or find_root()).resolve()
    if not (folder(root) / "features.toml").is_file():
        raise FeatureError("This project has no features yet. Put your files in data/ and run "
                           "`gradflo features draft`.")
    raw = _toml(folder(root) / "features.toml")
    try:
        project = Project(
            root=root, store=raw.get("store", "duckdb"),
            files={n: File(n, (root / f["path"]).resolve(), f.get("time") or None)
                   for n, f in raw.get("files", {}).items()},
            groups={}, approved=_toml(folder(root) / "approved.toml"),
            lists={n: FeatureList(n, x["rows"], x["time"], tuple(x["features"]))
                   for n, x in raw.get("lists", {}).items()})
        for name, g in raw.get("features", {}).items():
            project.groups[name] = _group(root, name, g)
    except KeyError as exc:
        raise FeatureError(f"features.toml: {exc} is missing from a section.") from exc
    _validate(project)
    # Which files a query reads is worked out by DuckDB, from the query itself.
    import duckdb

    con = duckdb.connect()
    for name, group in project.groups.items():
        if group.sql is not None:
            uses = store.check_sql(con, name, group.sql)
            for table in uses:
                if table not in project.files:
                    raise FeatureError(f"{name}: its SQL reads {table!r}, which is not one of the "
                                       f"[files] in features.toml.")
            project.groups[name] = replace(group, uses=uses)
    return project


def _group(root: Path, name: str, g: dict) -> Group:
    key = g["key"]
    sql = None
    if "sql" in g:
        path = root / g["sql"]
        if not path.is_file():
            raise FeatureError(f"{name}: the file {g['sql']} is missing.")
        sql = path.read_text(encoding="utf-8")
    age = g.get("max_age_hours")
    return Group(name=name, key=(key,) if isinstance(key, str) else tuple(key), time=g["time"],
                 columns=tuple(g["columns"]), file=None if sql is not None else g["file"], sql=sql,
                 written=g.get("written") or None, max_age_hours=None if age is None else float(age))


def _validate(project: Project) -> None:
    if project.store not in STORES:
        raise FeatureError(f"store is {project.store!r}; it can be {' or '.join(STORES)}.")
    seen: dict[str, str] = {}
    for g in project.groups.values():
        for part in ("key", "time", "columns"):
            if not getattr(g, part):
                raise FeatureError(f"{g.name}: fill in `{part}` in features.toml.")
        if g.sql is None and g.file not in project.files:
            raise FeatureError(f"{g.name}: {g.file!r} is not one of the [files] in features.toml.")
        for name in (g.name, *g.columns):
            if not _NAME.match(name):
                raise FeatureError(f"{g.name}: use letters, digits and _ for {name!r}.")
        for column in g.columns:
            if column in seen:
                raise FeatureError(f"{column} is in both {seen[column]} and {g.name}. "
                                   "A feature needs one name of its own.")
            seen[column] = g.name
    for x in project.lists.values():
        if x.rows not in project.files:
            raise FeatureError(f"{x.name}: {x.rows!r} is not one of the [files] in features.toml.")


# -------------------------------------------------------------------- load ---


def load(name: str, rows=None):
    """The rows of a feature list, each with its features as they stood at its date.

    Without `rows` you get the list's own rows: the training table. With `rows`,
    a table of your own with the same key and time columns, you get those rows
    back in the same order. Inside an MLflow run, the run records which features
    were used.
    """
    project = read_project()
    found = project.lists.get(name)
    if found is None:
        raise FeatureError(f"There is no feature list called {name!r}. "
                           f"You have: {', '.join(project.lists) or 'none'}.")
    wanted: dict[str, list[str]] = {}
    for feature in found.features:
        group = project.group_of(feature)
        state = project.state(group) if group else "unknown"
        if state != "approved":
            why = {"unknown": "is not in features.toml", "draft": "is not approved",
                   "changed": "has changed since it was approved"}[state]
            good = [c for g in project.groups.values() if project.state(g) == "approved"
                    for c in g.columns]
            raise FeatureError(f"{feature} {why}. A person can run `gradflo features approve`. "
                               f"Approved now: {', '.join(good) or 'nothing'}.")
        wanted.setdefault(group.name, []).append(feature)
    groups = [(project.groups[g], tuple(columns)) for g, columns in wanted.items()]

    con = project.connect()
    if rows is None:
        rows = con.execute(f"SELECT * FROM {store.q(found.rows)}").df()
    keys = list(dict.fromkeys(k for g, _ in groups for k in g.key))
    if missing := [c for c in (*keys, found.time) if c not in rows.columns]:
        raise FeatureError(f"The rows need the column {', '.join(missing)} for {name}.")
    if clash := [c for c in found.features if c in rows.columns]:
        raise FeatureError(f"The rows already have a column called {', '.join(clash)}.")
    if rows[found.time].isna().any():
        raise FeatureError(f"Some rows have no {found.time}, so there is no date to look back from.")
    at = rows[keys].assign(_time=rows[found.time]).reset_index(drop=True)
    if project.store == "feast":
        from gradflo import feast_store

        values = feast_store.join(project, at, groups)
    else:
        values = store.join(con, at, groups)
    values.index = rows.index
    out = rows.assign(**{c: values[c] for c in found.features})
    _record(project, found, groups)
    return out


def _record(project: Project, found: FeatureList, groups) -> None:
    """Write on the active MLflow run, if there is one, what it was trained on."""
    import mlflow

    if mlflow.active_run() is None:
        return
    prints = "".join(project.fingerprint(g) for g, _ in groups)
    mlflow.set_tags({
        "gradflo.feature_list": found.name,
        "gradflo.features": ", ".join(found.features),
        "gradflo.features_version": hashlib.sha256(prints.encode()).hexdigest()[:16],
        "gradflo.feature_store": project.store,
    })


# ------------------------------------------------------------------- draft ---


def _is_time(kind: str) -> bool:
    return kind.startswith(("TIMESTAMP", "DATE"))


def _guess(columns: dict[str, str], row_columns: set[str]) -> dict:
    """The likely key, time, written-at column and features of a table."""
    times = [c for c, kind in columns.items() if _is_time(kind)]
    written = next((c for c in times if len(times) > 1 and _WRITTEN.search(c)), None)
    time = next((c for c in times if c != written), None)
    plain = [c for c, kind in columns.items()
             if not _is_time(kind) and not kind.startswith(("DOUBLE", "FLOAT", "DECIMAL"))]
    key = [c for c in plain if c in row_columns] or [c for c in plain if _ID.search(c)][:1]
    rest = [c for c in columns if c not in times and c not in key]
    return {"key": key, "time": time or "", "written": written, "columns": rest}


def _section(title: str, values: dict) -> str:
    lines = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in values.items()
             if v is not None]
    return f"\n[{title}]\n" + "\n".join(lines) + "\n"


def _describe(con, name: str, sql: str) -> dict[str, str]:
    return {row[0]: row[1] for row in store.run(con, f"DESCRIBE {sql}", name).fetchall()}


def cmd_draft(args: argparse.Namespace) -> int:
    root = find_root()
    path = folder(root) / "features.toml"
    given = [Path(f).resolve() for f in args.files]
    found = given or [*sorted((root / "data").glob("*.parquet")),
                      *sorted((root / "data").glob("*.csv"))]
    queries = sorted(folder(root).glob("*.sql"))
    text = path.read_text(encoding="utf-8") if path.is_file() else HEADER
    raw = tomllib.loads(text)
    have = {(root / f["path"]).resolve() for f in raw.get("files", {}).values()}
    added: list[str] = []

    files = {n: File(n, (root / f["path"]).resolve(), f.get("time")) for n, f in
             raw.get("files", {}).items()}
    for file in found:
        if file in have:
            continue
        name = re.sub(r"\W+", "_", file.stem).strip("_").lower()
        if not _NAME.match(name) or name in files:
            raise FeatureError(f"Rename {file.name}: its name has to start with a letter, and "
                               "be the only one like it.")
        files[name] = File(name, file)
    if not files:
        raise FeatureError("There is nothing to draft from. Put Parquet or CSV files in data/, "
                           "or name them: `gradflo features draft my/file.parquet`.")

    con = store.connect(files)
    columns = {n: _describe(con, n, f"SELECT * FROM {store.q(n)}") for n in files}
    for name, file in files.items():
        if name not in raw.get("files", {}):
            guess = _guess(columns[name], set())
            files[name] = replace(file, time=guess["time"] or None)
            shown = file.path.relative_to(root) if file.path.is_relative_to(root) else file.path
            text += _section(f"files.{name}", {"path": shown.as_posix(), "time": guess["time"]})
            added.append(f"file {name}")

    rows = {x["rows"] for x in raw.get("lists", {}).values()}
    if args.rows:
        rows.add(next((n for n, f in files.items() if f.path == Path(args.rows).resolve()),
                      args.rows))
    if unknown := rows - set(files):
        raise FeatureError(f"{', '.join(unknown)} is not one of the files.")
    row_columns = {c for n in rows for c in columns[n]}

    groups = dict(raw.get("features", {}))
    read_by_sql: set[str] = set()
    for sql in queries:
        uses = store.check_sql(con, sql.stem, sql.read_text(encoding="utf-8"))
        read_by_sql.update(uses)
        if sql.stem in groups:
            continue
        query = sql.read_text(encoding="utf-8").strip().rstrip(";")
        guess = _guess(_describe(con, sql.stem, query), row_columns)
        groups[sql.stem] = {"sql": sql.relative_to(root).as_posix(), **guess}
        text += _section(f"features.{sql.stem}", groups[sql.stem])
        added.append(f"features {sql.stem} ({', '.join(guess['columns'])})")
    used = {g.get("file") for g in groups.values()}
    for name in files:
        if name in rows | read_by_sql | used or name in raw.get("files", {}):
            continue
        guess = _guess(columns[name], row_columns)
        if guess["columns"]:
            groups[name] = {"file": name, **guess}
            text += _section(f"features.{name}", groups[name])
            added.append(f"features {name} ({', '.join(guess['columns'])})")

    if args.rows:
        base = next(iter(rows - {x["rows"] for x in raw.get("lists", {}).values()}), args.rows)
        name = args.name or f"{base}_v1"
        if name in raw.get("lists", {}):
            raise FeatureError(f"There already is a list called {name}. Choose another --name.")
        fits = [c for g in groups.values() if set(g["key"]) <= row_columns for c in g["columns"]]
        text += _section(f"lists.{name}", {
            "rows": base, "time": files[base].time or "", "features": fits})
        added.append(f"list {name}")

    folder(root).mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    if not added:
        print("Nothing new: every file is already in features/features.toml.")
        return 0
    print("Added to features/features.toml:\n")
    for line in added:
        print(f"  {line}")
    print("\nThe keys and times are guesses from the names. Read them, correct what is wrong, "
          "then run:\n\n  uv run gradflo features approve")
    return 0


# ----------------------------------------------------------- approve, list ---


def _dates(project: Project, group: Group) -> tuple[str, str]:
    """('checked' | 'vouched' | 'failed', why)."""
    if group.sql is None:
        return "vouched", "a ready-made table, so nobody but you can say its dates are right"
    if undated := [n for n in group.uses if not project.files[n].time]:
        return "vouched", f"{', '.join(undated)} has no `time`, so the dates cannot be checked"
    compared, problem = store.date_check(project.files, group)
    if problem:
        return "failed", problem
    if not compared:
        return "vouched", "there were no earlier values to compare"
    return "checked", f"{compared:,} values stayed the same when later rows were left out"


def _print_group(project: Project, group: Group, info: dict) -> None:
    source = (group.sql and f"calculated by features/{group.name}.sql from {', '.join(group.uses)}"
              ) or f"ready-made in {project.files[group.file].path.name}"
    age = f", at most {group.max_age_hours:g} hours old" if group.max_age_hours else ""
    print(f"\n{group.name}  ({source})")
    print(f"  one value per {' and '.join(group.key)}, dated by {group.time}{age}")
    print(f"  {info['rows']:,} rows, {info['first']} to {info['last']}")
    for f in info["features"]:
        print(f"    {f['name']:<28} {f['empty']:>5.0%} empty   {f['min']} to {f['max']}")


def cmd_list(args: argparse.Namespace) -> int:
    project = read_project()
    con = project.connect()
    for group in sorted(project.groups.values(), key=lambda g: project.state(g) != "approved"):
        _print_group(project, group, store.summary(con, group))
        state, record = project.state(group), project.approved.get(group.name, {})
        if state == "approved":
            print(f"  approved by {record['by']} on {record['on'][:10]}, dates {record['dates']}")
        else:
            print("  NOT APPROVED" + (": changed since it was approved" * (state == "changed")))
    for x in project.lists.values():
        print(f"\nlist {x.name}: rows from {x.rows}, dated by {x.time}, {len(x.features)} features")
    print(f"\nstore: {project.store}")
    return 0


def _person(root: Path) -> str:
    try:
        name = subprocess.run(["git", "config", "user.name"], cwd=root, capture_output=True,
                              encoding="utf-8", errors="replace").stdout.strip()
    except OSError:
        name = ""
    return name or getpass.getuser()


def cmd_approve(args: argparse.Namespace) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise FeatureError("A person has to approve features, in a terminal.")
    project = read_project()
    waiting = [g for g in project.groups.values() if project.state(g) != "approved"]
    if not waiting:
        print("Everything is approved.")
        return 0
    con = project.connect()
    # A group that is no longer in features.toml loses its approval.
    records = {n: r for n, r in project.approved.items() if n in project.groups}
    failed = 0
    for group in waiting:
        _print_group(project, group, store.summary(con, group))
        dates, why = _dates(project, group)
        if dates == "failed":
            print(f"  CANNOT BE APPROVED: {why}")
            failed += 1
            continue
        print(f"  dates {dates}: {why}")
        if input("  Approve? Type yes: ").strip().lower() != "yes":
            print("  left as a draft")
            continue
        records[group.name] = {
            "fingerprint": project.fingerprint(group), "by": _person(project.root),
            "on": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dates": dates}
        body = "# Written by `gradflo features approve`. Commit it with features.toml.\n"
        body += "".join(_section(n, r) for n, r in records.items())
        (folder(project.root) / "approved.toml").write_text(body, encoding="utf-8", newline="\n")
        print("  approved")
    return 1 if failed else 0


def cmd_use(args: argparse.Namespace) -> int:
    project = read_project()
    if args.store == "feast":
        from gradflo import feast_store

        feast_store.prepare()
    path = folder(project.root) / "features.toml"
    text, changed = re.subn(r'(?m)^store\s*=.*$', f'store = "{args.store}"',
                            path.read_text(encoding="utf-8"), count=1)
    if not changed:
        text = f'store = "{args.store}"\n\n{text}'
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"This project now joins features with {args.store}. Nothing else changes.")
    return 0


# --------------------------------------------------------------- the panel ---


def stamp(root: Path) -> str | None:
    """Changes when the features or their data change. Standard library only."""
    try:
        raw = _toml(folder(root) / "features.toml")
        paths = [*sorted(folder(root).glob("*")),
                 *(root / f["path"] for f in raw.get("files", {}).values())]
    except (FeatureError, KeyError, TypeError, AttributeError):
        paths = sorted(folder(root).glob("*"))
    if not paths:
        return None
    seen = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file()]
    return hashlib.sha256(repr(seen).encode()).hexdigest()[:16]


def describe(project: Project) -> dict:
    """Everything the panel shows about the features, as plain JSON values."""
    con = project.connect()
    groups = []
    for group in project.groups.values():
        record = project.approved.get(group.name, {})
        item = {
            "name": group.name, "key": list(group.key), "time": group.time,
            "max_age_hours": group.max_age_hours, "state": project.state(group),
            "by": record.get("by"), "on": record.get("on"), "dates": record.get("dates"),
            "source": f"features/{group.name}.sql" if group.sql is not None
                      else project.files[group.file].path.name,
            "sql": group.sql, "uses": list(group.uses)}
        try:
            item |= store.summary(con, group) | {"preview": store.preview(con, group)}
        except FeatureError as exc:
            item["error"] = str(exc)
        groups.append(item)
    return {"store": project.store, "groups": groups,
            "lists": [{"name": x.name, "rows": x.rows, "features": list(x.features)}
                      for x in project.lists.values()]}


COMMANDS = {"draft": cmd_draft, "approve": cmd_approve, "list": cmd_list, "use": cmd_use}


def add_parser(sub) -> None:
    p = sub.add_parser(
        "features", help="the feature store: draft, approve and list features (experimental)",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = p.add_subparsers(dest="action", required=True)
    a = action.add_parser("draft", help="add your files and SQL to features/features.toml")
    a.add_argument("files", nargs="*", help="Parquet or CSV files (default: all of data/)")
    a.add_argument("--rows", metavar="FILE",
                   help="also start a list: the file with one row per prediction")
    a.add_argument("--name", help="the name of that list (default: the file's name and _v1)")
    action.add_parser("approve", help="check what is new or changed, and say yes to it")
    action.add_parser("list", help="show every feature, and who approved it")
    a = action.add_parser("use", help="choose what does the joins")
    a.add_argument("store", choices=STORES)


def cmd_features(args: argparse.Namespace) -> int:
    return COMMANDS[args.action](args)


if __name__ == "__main__":  # started by the panel, so that it never loads DuckDB itself
    try:
        print(json.dumps(describe(read_project(Path(sys.argv[1])))))
    except FeatureError as exc:
        print(json.dumps({"error": str(exc)}))
