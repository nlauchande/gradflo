# Serve a model

This guide gets predictions from a trained model on your own machine, over HTTP or for a whole file.

You need the run ID of a model. Scripts print it on their last line, and it is on the run's page in MLflow. Any model address works in its place, such as `models:/progression@live`.

Keep `uv run gradflo start` running, and use a second terminal inside the project. `gradflo deploy` looks for MLflow on port 5001. If gradflo printed another address, add `--tracking-uri` with that address.

## Answer requests over HTTP

```bash
uv run gradflo deploy <run-id> --mode realtime
```

Wait for `Press Ctrl-C to stop`. Then, from another terminal, send it a CSV file whose first line names the columns:

```bash
curl http://127.0.0.1:5050/invocations -H 'Content-Type: text/csv' --data-binary @rows.csv
```

or JSON. This is one row for the regression template:

```bash
curl http://127.0.0.1:5050/invocations -H 'Content-Type: application/json' \
  -d '{"dataframe_split": {
        "columns": ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"],
        "data": [[0.045, -0.045, -0.006, -0.016, 0.125, 0.125, 0.019, 0.034, 0.032, -0.005]]}}'
```

```json
{"predictions": [151.88384609175768]}
```

If a column is missing, the answer is an error that names it. If a value is wrong but still a number, you get a prediction anyway. When the caller is an agent, [the agent tools](connect-an-agent.md) are safer.

To serve a second model at the same time, give it a port of its own with `--port 5060`. gradflo stops with an error if something already answers on the port.

> The server has no password. By default only your machine can reach it. Do not pass `--host 0.0.0.0` on a network you do not trust.

## Score a file

```bash
uv run gradflo deploy <run-id> --mode batch --input rows.csv
```

This writes `rows.predictions.csv` next to the input, with one `prediction` per row in the same order. The input can be CSV, Parquet, JSON or JSON Lines. Choose another place with `--output`.

## Give a model a lasting name

A run ID changes every time you train. To keep one address for whichever model is current, register it and give it an alias:

```python
import mlflow

version = mlflow.register_model("runs:/<run-id>/model", "progression")
mlflow.MlflowClient().set_registered_model_alias("progression", "live", version.version)
```

Run that in a notebook. Then use the name anywhere a run ID goes:

```bash
uv run gradflo deploy models:/progression@live --mode batch --input rows.csv
```

After training a better model, run the Python again with its run ID. The alias moves to the new version.

## Check first

Add `--dry-run` to any of these to see what would happen without doing it.
