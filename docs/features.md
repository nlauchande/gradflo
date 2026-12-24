# The feature store

*Experimental.* One approved list of features that every model in your project draws from. You describe each feature once, a person says yes to it, and `load` gives any row the values that were known at its date.

![How the feature store works](images/feature-store.png)

For one model on one or two files, a short DuckDB query is enough. The store pays off once several models share features, or once an agent does the work.

## Try it

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new late-flights --template feature-store
cd late-flights
uv run python train.py --no-features     # flight details only
uv run python train.py                   # with the approved features
uv run gradflo start --panel             # see the features and their values
```

The example has 101,140 real flights out of LaGuardia in 2013 and asks, two hours before departure, whether each will land 30 minutes late or more. Trained on January to October and tested on November and December:

| Trained on | ROC AUC (0.5 is guessing, 1 is perfect) |
|---|---|
| Flight details: airline, destination, distance, hour, weekday | 0.643 |
| The same, and the nine approved features | 0.730 |

## Your own data

Put Parquet or CSV files in `data/`, in any gradflo project.

```bash
uv run gradflo features draft --rows data/orders.parquet   # the file with one row per prediction
uv run gradflo features approve
uv run gradflo features list
```

`draft` writes `features/features.toml` with a guess at each file's key and dates. Read it and correct it. It never changes what is already there, so run it again whenever you add a file or a query.

```toml
store = "duckdb"

[files.departures]                  # your data, and when each row became known
path = "data/departures.parquet"
time = "left_at"

[features.airport_recent]           # features calculated by a query
sql = "features/airport_recent.sql"
key = "origin"
time = "known_at"
max_age_hours = 3
columns = ["airport_delay_3h", "airport_departures_3h"]

[features.weather]                  # features that are ready-made in a file
file = "weather"
key = "origin"
time = "measured_at"
written = "saved_at"
columns = ["temp", "humid"]

[lists.flight_delay_v1]             # what a model trains on
rows = "flights"
time = "predict_at"
features = ["airport_delay_3h", "temp"]
```

- **`time`** is when a value became known, not what it is about. An average over a whole day is known when the day is over.
- **`written`** is when the row was saved, if your data says so. A value counts only once it was written, so a correction made on Friday is not seen on Tuesday.
- **`max_age_hours`** is how old a value may be. Leave it out for no limit.
- A time without a zone counts as UTC. A date without a time counts as known from the start of that day.
- A query is one `SELECT`. It reads the `[files]` by name and nothing else: no other files, and not the internet.

Commit the `features/` folder. `approved.toml` in it says who approved what.

## What it protects you from

| Mistake | What happens |
|---|---|
| A value from after the prediction | It never gets in: a row only sees what was known at its date |
| A value written late, under an old date | It is not seen before it was written, if you name the `written` column |
| A query with a wrong date, such as a whole day's delays stamped at midnight | It cannot be approved. gradflo runs the query again without the later rows, at five moments in your data, and an honest value does not change |
| A feature nobody approved, or one that changed since | `load` stops and names it |

Two limits:

- **A ready-made column cannot be checked.** gradflo did not run the calculation, so the person who approves it vouches for its dates. The list says which is which.
- **On your own machine, approval is a guardrail and not a lock.** `approve` asks a person in a terminal, but whoever can edit the project's files, an agent included, can edit the approvals too. They are in git, so a review shows it.

## What a run records

Call `load` inside an MLflow run and the run keeps four tags: `gradflo.feature_list`, `gradflo.features`, `gradflo.features_version` (it changes when any definition does) and `gradflo.feature_store`. Outside a run nothing is recorded.

## In the control panel

`uv run gradflo start --panel` lists the features: what each is, where it comes from, who approved it, how much is empty, its newest rows and its query. The panel only reads. Approving stays in the terminal.

**Start DuckDB UI** opens [DuckDB's own page](https://duckdb.org/docs/current/core_extensions/ui.html) over the same data, with your files under `files` and the features under `features`.

- It needs the internet. DuckDB downloads the UI the first time, and its page comes from `ui.duckdb.org` each time. Your data stays on your machine, and that page can read it.
- It has no password. It answers on this machine only and refuses other websites, but any person or program on the machine can use it while it runs. So gradflo locks it first: it reads the project's feature files, and cannot change them or open anything else.
- It stops with **Close it**, or when gradflo stops. The rest of the panel works without it.
- DuckDB does not offer the UI on every machine. The panel says so if it cannot start.

## Joining with Feast instead

[Feast](https://feast.dev) is optional:

```bash
uv run gradflo features use feast     # and `use duckdb` to go back
```

Your features, approvals and `load` stay the same, and so do the values: a test compares the two. What changes is that Feast does the join, and leaves an ordinary Feast project in `.gradflo/feast/`. Choose it if you already work with Feast or expect to move to it. It is slower (about 15 seconds against 3 for the example) and gradflo does not yet connect it to a warehouse such as Snowflake or BigQuery, or use it for live predictions.

Feast needs an older pandas than gradflo, so uv gives it an environment of its own the first time you switch, about 540 MB. A project that never switches never downloads it.
