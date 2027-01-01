# Join features with Feast

gradflo joins features with DuckDB. If you already use [Feast](https://feast.dev), or expect to, it can do the join instead. You need a project with [a feature list](build-a-feature-list.md).

## Switch

```bash
uv run gradflo features use feast
```

The first time, uv downloads Feast into an environment of its own, about 540 MB. Your features, approvals and calls to `load` stay the same, and so do the values.

## Find the Feast project

After the next `load`, an ordinary Feast project is in `.gradflo/feast/`, with a `feature_store.yaml` you can open with Feast's own tools.

## Switch back

```bash
uv run gradflo features use duckdb
```

## Before you choose it

- It is slower. On the 101,140 rows of the flights example, `load` took about 10 seconds with Feast on a 4-core machine, and a few with DuckDB.
- gradflo does not connect it to a warehouse such as Snowflake or BigQuery, and does not use it for live predictions.
