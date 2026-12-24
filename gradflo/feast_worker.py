"""Joins features with Feast. Runs in Feast's own environment, never in gradflo's.

    python feast_worker.py <request.json>

Feast needs pandas 2 and gradflo needs pandas 3, so the two exchange files:
feast_store.py writes the rows and the approved features as Parquet, and this
script writes the joined values back. It imports nothing from gradflo.
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path


def main(request: dict) -> None:
    import pandas as pd
    from feast import Entity, FeatureService, FeatureStore, FeatureView, Field, FileSource
    from feast.types import Bool, Float64, String, UnixTimestamp
    from feast.value_type import ValueType

    kinds = {"float": Float64, "string": String, "bool": Bool, "time": UnixTimestamp}
    keys = {"int": ValueType.INT64, "string": ValueType.STRING}
    entities = {name: Entity(name=name, join_keys=[name], value_type=keys[kind])
                for name, kind in request["keys"].items()}
    views = [FeatureView(
        name=g["name"], entities=[entities[k] for k in g["key"]], online=False,
        ttl=timedelta(hours=g["max_age_hours"] or 0),  # 0 is no limit
        schema=[Field(name=c, dtype=kinds[kind]) for c, kind in g["columns"].items()],
        source=FileSource(
            name=f"{g['name']}_file", path=g["path"], timestamp_field="event_timestamp",
            **({"created_timestamp_column": "created"} if g["written"] else {})),
    ) for g in request["groups"]]
    feast = FeatureStore(request["repo"])
    service = FeatureService(name=request["list"], features=views)
    feast.apply([*entities.values(), *views, service])

    rows = pd.read_parquet(request["rows"])
    names = [f"{g['name']}:{c}" for g in request["groups"] for c in g["columns"]]
    # Without this, Feast hands over values that were written after the row's date.
    strict = any(g["written"] for g in request["groups"])
    out = feast.get_historical_features(
        entity_df=rows, features=names, filter_by_created_timestamp=strict).to_df()
    columns = [c for g in request["groups"] for c in g["columns"]]
    # Feast returns the rows in an order of its own.
    out.sort_values("gradflo_row")[["gradflo_row", *columns]].to_parquet(request["out"])


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
