"""The other half of `gradflo features use feast`: asking Feast for the joins.

Feast cannot be installed next to gradflo, because the two need different
versions of pandas. uv gives it an environment of its own the first time a
project switches, and feast_worker.py runs in there. What Feast works with is
left in .gradflo/feast/, as an ordinary Feast project.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from gradflo import store
from gradflo.store import FeatureError

HERE = Path(__file__).parent
REQUIREMENTS = HERE / "feast-requirements.txt"
CONFIG = """\
project: gradflo
registry: registry.db
provider: local
offline_store:
  type: duckdb
online_store:
  type: sqlite
  path: online.db
entity_key_serialization_version: 3
"""


def _uv(*args: str, **kwargs) -> subprocess.CompletedProcess:
    uv = os.environ.get("UV") or shutil.which("uv")  # `uv run` says where it is
    if uv is None:
        raise FeatureError("Feast needs uv, which is not on this machine's PATH.")
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    env["FEAST_USAGE"] = "False"
    return subprocess.run(
        [uv, "run", "--no-project", "--python", "3.13", "--with-requirements", str(REQUIREMENTS),
         "python", *args], env=env, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
        **kwargs)


def prepare() -> None:
    """Download Feast's environment, showing uv's progress."""
    print("Getting Feast ready. The first time downloads about 540 MB.", flush=True)
    if _uv("-c", "import feast").returncode:
        raise FeatureError("uv could not set up Feast, so nothing has changed.")


def join(project, rows, groups):
    """What store.join does, done by Feast."""
    con = project.connect()
    folder = project.root / ".gradflo" / "feast"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "feature_store.yaml").write_text(CONFIG, encoding="utf-8")
    (folder / "registry.db").unlink(missing_ok=True)  # only what is approved now
    request = {"repo": str(folder), "list": "gradflo", "keys": {}, "groups": []}
    for group, wanted in groups:
        store.read_group(con, group)
        kinds = {r[0]: r[1] for r in con.execute("DESCRIBE g").fetchall()}
        path = folder / f"{group.name}.parquet"
        columns = ", ".join(
            [store.q(k) for k in group.key]
            + [f"{store.q(c)}::DOUBLE AS {store.q(c)}" if store.is_number(kinds[c]) else store.q(c)
               for c in wanted]
            + ["_time AS event_timestamp", "_written AS created"])
        _write(con, f"SELECT {columns} FROM g", path)
        for k in group.key:
            request["keys"][k] = "int" if store.is_number(kinds[k]) else "string"
        request["groups"].append({
            "name": group.name, "key": group.key, "path": str(path),
            "written": group.written is not None, "max_age_hours": group.max_age_hours,
            "columns": {c: _kind(kinds[c]) for c in wanted}})

    con.register("rows_in", rows)
    with tempfile.TemporaryDirectory(prefix="gradflo-feast-") as tmp:
        ask, answer = Path(tmp) / "rows.parquet", Path(tmp) / "out.parquet"
        keys = "".join(f"{store.q(k)}, " for k in request["keys"])
        _write(con, f"SELECT {keys}_time::TIMESTAMPTZ AS event_timestamp, "
                    "row_number() OVER () AS gradflo_row FROM rows_in", ask)
        request |= {"rows": str(ask), "out": str(answer)}
        (Path(tmp) / "request.json").write_text(json.dumps(request), encoding="utf-8")
        result = _uv(str(HERE / "feast_worker.py"), str(Path(tmp) / "request.json"),
                     capture_output=True)
        if result.returncode:
            raise FeatureError("Feast could not do the join:\n"
                               + "\n".join(result.stderr.strip().splitlines()[-12:]))
        import pandas as pd

        return pd.read_parquet(answer).drop(columns="gradflo_row").reset_index(drop=True)


def _write(con, sql: str, path: Path) -> None:
    import pyarrow.parquet

    # DuckDB itself is not allowed to write anything here.
    pyarrow.parquet.write_table(con.sql(sql).to_arrow_table(), path)


def _kind(kind: str) -> str:
    if store.is_number(kind):
        return "float"
    if kind == "BOOLEAN":
        return "bool"
    return "time" if kind.startswith(("TIMESTAMP", "DATE")) else "string"
