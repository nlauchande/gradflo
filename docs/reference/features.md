# Features

The feature store is experimental. Its commands are under [`gradflo features`](commands.md#gradflo-features).

## features.toml

`features/features.toml` says what the features are. It is yours to edit.

```toml
store = "duckdb"

[files.orders]
path = "data/orders.parquet"
time = "ordered_at"

[files.visits]
path = "data/visits.csv"
time = "visited_at"

[features.visits]
file = "visits"
key = "customer_id"
time = "visited_at"
max_age_hours = 720
columns = ["pages"]

[features.customer_spend]
sql = "features/customer_spend.sql"
key = "customer_id"
time = "ordered_at"
columns = ["spent_90d"]

[lists.orders_v1]
rows = "orders"
time = "ordered_at"
features = ["pages", "spent_90d"]
```

`store` is `duckdb` (the default) or `feast`. Change it with `gradflo features use`.

### `[files.<name>]`: a data file

| Key | Meaning | Required |
|---|---|---|
| `path` | A Parquet or CSV file, from the project's folder | Yes |
| `time` | The column that says when each row became known | No. Without it, dates of queries that read the file cannot be checked |

### `[features.<name>]`: a group of features

| Key | Meaning | Required |
|---|---|---|
| `file` or `sql` | The name of a file above that already has the values, or the path of a query that calculates them | One of them |
| `key` | The column that a value belongs to, or a list of columns | Yes |
| `time` | The column that says when a value became known | Yes |
| `columns` | The features. Each name can be in one group only, and has letters, digits and `_` | Yes |
| `written` | The column that says when the row was saved. A value counts only from then on | No |
| `max_age_hours` | How old a value may be. The limit itself still counts | No, which means any age |

A group has one row per key and time. Two rows with different values are an error.

### `[lists.<name>]`: what a model trains on

| Key | Meaning |
|---|---|
| `rows` | The name of the file with one row per prediction |
| `time` | Its column with the moment of each prediction |
| `features` | The features to join, from any groups |

### Times

A time without a zone counts as UTC. A date without a time counts as known from the start of that day.

### Queries

A query is one `SELECT` in a `.sql` file. It can read the `[files]` by name and nothing else: no other files, and not the internet. Windows with `RANGE BETWEEN INTERVAL ...` are refused with an error. [Use a join instead](../how-to/build-a-feature-list.md#4-calculate-features-with-sql).

## Approval

| State | Meaning |
|---|---|
| draft | Never approved |
| approved | Approved, and unchanged since |
| changed | Its key, time, `written`, age limit, columns, query, or the path or `time` of a file it reads changed after approval |

New data in the same file does not change the state.

`gradflo features approve` says one of three things about dates:

| Dates | Meaning |
|---|---|
| checked | The query gave the same values when later rows were left out, at five moments in the data |
| vouched | gradflo could not check, so the person approving vouches: a ready-made file, a file without `time`, or nothing to compare |
| failed | A value changed when later rows were left out. The group cannot be approved |

`features/approved.toml` records for each group its fingerprint, who approved it, when, and `checked` or `vouched`. gradflo writes it. Commit it with `features.toml`.

## load()

```python
from gradflo.features import load

load(name, rows=None)
```

Returns a pandas table: the list's rows, each with its features as they stood at that row's time.

| Argument | Meaning |
|---|---|
| `name` | The list's name |
| `rows` | A pandas table of your own, with the same key and time columns. You get those rows back, in the same order. Without it, the list's own rows are used |

A feature with no value at that time is empty. Numbers come back as floats.

`load` raises `gradflo.store.FeatureError` when a feature is not approved or has changed, when `rows` lacks a key or time column or already has a column with a feature's name, or when a row has no time.

## What a run records

When `load` is called inside an MLflow run, the run gets these tags:

| Tag | Value |
|---|---|
| `gradflo.feature_list` | The list's name |
| `gradflo.features` | The features in it |
| `gradflo.features_version` | A short code that changes when any definition does |
| `gradflo.feature_store` | `duckdb` or `feast` |
