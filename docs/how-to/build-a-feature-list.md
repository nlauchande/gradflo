# Build a feature list

Use this to give several models one approved set of features, each with the value that was known at the time. The feature store is experimental. For one model on one file, a short query in `load_data` is enough.

To learn how it works first, do [the late flights tutorial](../tutorials/late-flights.md).

## 1. Put your files in `data/`

Parquet or CSV. One file has a row for each prediction, for example one per order. The others hold what you know: visits, payments, weather. Each needs:

- a **key** that it shares with the prediction rows, such as `customer_id`
- a **time** column that says when each row became known

## 2. Draft the list

Name the file with one row per prediction:

```bash
uv run gradflo features draft --rows data/orders.parquet
```

```text
Added to features/features.toml:

  file orders
  file visits
  features visits (pages)
  list orders_v1
```

## 3. Correct the guesses

`draft` guesses keys and times from the column names. Open `features/features.toml` and check each one:

- Is `time` when the value became **known**, and not what it is about? A total for a day is known when the day is over.
- Is there a column that says when the row was saved? Name it under `written`, and late corrections are not seen too early.
- Can a value be too old to use? Set `max_age_hours`.

Each part of the file is described in the [feature reference](../reference/features.md).

## 4. Calculate features with SQL

Write one `SELECT` per file in `features/`. It reads your files by name. This one, `features/customer_spend.sql`, adds up what a customer spent in the 90 days before each order:

```sql
SELECT o.customer_id, o.ordered_at, sum(p.amount) AS spent_90d
FROM (SELECT DISTINCT customer_id, ordered_at FROM orders) o
JOIN orders p
  ON p.customer_id = o.customer_id
 AND p.ordered_at <= o.ordered_at
 AND p.ordered_at > o.ordered_at - INTERVAL 90 DAY
GROUP BY o.customer_id, o.ordered_at
```

Draft again to add it. What is already in the file is left as it is:

```bash
uv run gradflo features draft
```

Then add the new feature's name to your list, under `[lists.orders_v1]`:

```toml
features = ["pages", "spent_90d"]
```

> Is the thing you are predicting part of the sum? Here the order's own amount is included. If the amount is what you predict, use `<` in place of `<=`, and do not let the answer leak in.

## 5. Approve

```bash
uv run gradflo features approve
```

It shows each new or changed group and asks for a `yes`. It needs a person at a terminal. For a query, gradflo first checks that no value uses the future, and refuses it if one does. For a ready-made file it cannot check, so your `yes` vouches for its dates.

## 6. Train on it

```python
from gradflo.features import load

table = load("orders_v1")                     # one row per prediction, with its features
mine = load("orders_v1", rows=new_orders)     # the same features for rows of your own
```

Put the first line in your `load_data`. Split the result by time, not at random.

## 7. Commit

```bash
git add features
git commit -m "Add the orders feature list"
```

`features/approved.toml` records who approved what, so a review shows it. Your `data/` folder is not in git.

## When a definition changes

`load` stops and names a feature that changed after it was approved. Run `uv run gradflo features approve` again. If `load` says a feature is a draft, it is waiting for the same thing.
