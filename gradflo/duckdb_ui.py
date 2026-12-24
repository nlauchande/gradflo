"""DuckDB's own screen, over this project's features. Started by the panel's Open button.

    python -m gradflo.duckdb_ui <project> <port>

DuckDB's UI is an add-on that DuckDB downloads once, and its page comes from
ui.duckdb.org each time, so it needs the internet. The data stays here.

It has no password. Other websites cannot send it queries, but any program or
person on this computer can while it runs. So the connection is locked before it
starts answering: it reads this project's feature files, and cannot change them,
open other files or go online.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from gradflo import features, store


def open_project(root: Path):
    """An in-memory database: `files` as they are, and `features` as models get them."""
    import duckdb

    project = features.read_project(root)
    con = duckdb.connect()
    con.execute("SET timezone = 'UTC'")
    for schema in ("files", "features"):
        con.execute(f"CREATE SCHEMA {schema}")
    for f in project.files.values():
        con.execute(f"CREATE VIEW files.{store.q(f.name)} AS SELECT * FROM {store.reader(f.path)}")
    for g in project.groups.values():
        columns = ", ".join(map(store.q, (*g.key, g.time, *g.columns)))
        # The UI asks from connections of its own, so say where each file is.
        files = ", ".join(f"{store.q(n)} AS (SELECT * FROM memory.files.{store.q(n)})"
                          for n in (g.uses or (g.file,)))
        store.run(con, f"CREATE VIEW features.{store.q(g.name)} AS WITH {files} "
                       f"SELECT {columns} FROM {store.relation(g)}", g.name)
    return con, project


def main(root: Path, port: int) -> None:
    con, project = open_project(root)
    import duckdb

    try:
        con.execute("INSTALL ui")
        con.execute("LOAD ui")
    except duckdb.Error as exc:
        sys.exit("DuckDB downloads its UI the first time, and that did not work. Check that this "
                 f"computer is online.\n{str(exc).splitlines()[0]}")
    con.execute(f"SET ui_local_port = {int(port)}")
    paths = ", ".join(store.text(f.path.as_posix()) for f in project.files.values())
    con.execute(f"SET allowed_paths = [{paths}]")
    # Where the UI keeps its own notebooks.
    own = (Path.home() / ".duckdb" / "extension_data" / "ui").as_posix()
    con.execute(f"SET allowed_directories = [{store.text(own)}]")
    con.execute("CALL start_ui_server()")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    print("ready", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), int(sys.argv[2]))
    except store.FeatureError as exc:
        sys.exit(str(exc))
