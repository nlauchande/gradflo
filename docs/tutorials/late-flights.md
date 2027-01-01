# Predict late flights with approved features

In this tutorial you will train a model that predicts, two hours before departure, whether a flight will land 30 minutes late or more. You will use gradflo's feature store, which is experimental, and see it stop a mistake that makes models look better than they are.

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It helps to have done [Train your first model](first-model.md). The data, 101,140 real flights out of New York's LaGuardia airport in 2013, comes with the project.

## Create and start the project

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new late-flights --template feature-store
cd late-flights
uv run gradflo start
```

When JupyterLab opens, choose **File > New > Terminal**. Type every command below in that terminal.

## Train without the features

Start with what is on the timetable: airline, destination, distance, hour and weekday.

```bash
python train.py --no-features
```

```text
flight details only: roc_auc=0.643, average_precision=0.234
```

A `roc_auc` of 0.5 is guessing and 1 is perfect, so 0.643 is not much better than a guess.

## Train with the features

```bash
python train.py
```

```text
with features: roc_auc=0.730, average_precision=0.365
```

That is a clear improvement. The model now also knows how late planes have been leaving the airport, how late this plane landed last time, and the weather.

## See what the features are

```bash
gradflo features list
```

The first one looks like this:

```text
airport_recent  (calculated by features/airport_recent.sql from departures)
  one value per origin, dated by known_at, at most 3 hours old
  6,702 rows, 2013-01-01 to 2014-01-01
    airport_delay_3h                0% empty   -16 to 331.6
    airport_departures_3h           0% empty   1 to 76
  approved by gradflo (example data) on 2026-12-23, dates checked
```

Notice two things. Every value has a date on which it became known, and somebody approved it.

## Add a feature of your own

Perhaps the average delay over the day helps too. In JupyterLab, open the `features` folder, make a new text file there called `airport_day.sql`, and put this in it:

```sql
-- The average delay at each airport, per day.
SELECT origin, date_trunc('day', left_at) AS day, avg(dep_delay) AS airport_delay_day
FROM departures
GROUP BY origin, day
```

Save it, then ask gradflo to add it to the list:

```bash
gradflo features draft
```

```text
Added to features/features.toml:

  features airport_day (airport_delay_day)
```

## Watch it get caught

```bash
gradflo features approve
```

```text
airport_day  (calculated by features/airport_day.sql from departures)
  one value per origin, dated by day
  ...
  CANNOT BE APPROVED: uses the future: 1 of 80 values dated up to 2013-03-21 14:14
  change when later rows are left out. ...
```

Look at the query again. It stamps a whole day's average at midnight, when that day has only begun. A flight at 9 in the morning would be told about delays that happen in the evening. The model would score well here and fail in real life.

gradflo found this by running your query again without the later rows, and seeing the answer change.

## Put it right

The average of a day is known when the day is over, so move its date to the next midnight. Change the second line of `airport_day.sql` to:

```sql
SELECT origin, date_trunc('day', left_at) + INTERVAL 1 DAY AS day, avg(dep_delay) AS airport_delay_day
```

Save, and approve again:

```bash
gradflo features approve
```

```text
  dates checked: 1,098 values stayed the same when later rows were left out
  Approve? Type yes:
```

Type `yes`. The approval carries your name from git.

## Train on your feature

A model only gets the features on its list. Open `features/features.toml`, find `[lists.flight_delay_v1]`, and add yours to the end of `features`:

```toml
features = [
    "airport_delay_3h", "airport_departures_3h", "plane_last_arr_delay",
    "temp", "wind_speed", "visib", "precip", "pressure", "humid",
    "airport_delay_day",
]
```

```bash
python train.py
```

```text
with features: roc_auc=0.734, average_precision=0.378
```

Up from 0.730 to 0.734. That is small, and it is honest: yesterday's delays say a little about today's.

## What you have done

You trained a model on features that were known in time, wrote a feature that was not, and fixed it. Press **Ctrl-C** in the first terminal to stop gradflo.

- To do this with your own files, follow [Build a feature list](../how-to/build-a-feature-list.md).
- To understand why dates matter so much, read [Features and time](../explanation/features-and-time.md).
- To carry on learning, go to [Let an agent use your model](agent-tools.md).
