---
name: gradflo-model-tools
description: Turn a model trained in a gradflo project into tools an agent can call over MCP, and use those tools safely. Use when someone wants an agent to call their trained model, asks to connect, serve or expose a gradflo model as a tool, mentions gradflo.tools_server or model_tool.toml, or when describe_model, predict, check_input or explain_prediction are among your tools, especially after a call comes back refused or with warnings.
---

# Gradflo models as agent tools

`gradflo.tools_server` serves one trained model over MCP. It refuses input it cannot read safely, warns when a case is unlike the training data, and says how sure the model can honestly be.

- Connecting a model: start at [Set up](#set-up).
- The tools are already connected: go to [Use the tools](#use-the-tools).

## Set up

Run everything inside the gradflo project, the folder with `train.py`. Where a step says to ask the user and they are not there, leave that part out, go on, and ask at the end. Do not fill it in yourself.

### 1. Check that this gradflo has the server

```bash
uv run python -m gradflo.tools_server --help
```

`No module named gradflo.tools_server` means the project's gradflo is older than this feature. Offer to update it with `uv lock --upgrade-package gradflo`, which changes `uv.lock`.

### 2. Train into the project's own store

The server only loads models from the project's store in `.gradflo/`, or from `MLFLOW_TRACKING_URI` if `.env` sets it. A plain `uv run python train.py` in an ordinary terminal does **not** log there. It makes a separate `mlflow.db` and `mlruns/`, and the server then says `No tracking store` or that the run was not found.

If the user already has a run they like, skip the training. Otherwise start gradflo. It does not return, so run it in the background and send its output to a file:

```bash
mkdir -p .gradflo
uv run gradflo start --no-browser > .gradflo/start.log 2>&1 &
echo $! > .gradflo/start.pid
```

Wait for the line `set MLFLOW_TRACKING_URI=http://127.0.0.1:<port>` in that file. Wait five more seconds and check that `Stopping` or `MLflow stopped unexpectedly` has not followed: if another program took the port, the address belongs to that program. Then start it again. When it holds, train with that address:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:<port> uv run python train.py
```

The templates end with `MLflow run: <run-id>`. In the classification template `--sweep` tries nine settings, and that last line is then the run with the best `roc_auc`. Serve that one: the parent run has no model. Then stop gradflo with `kill -TERM $(cat .gradflo/start.pid)`. The tools do not need it.

### 3. Look at what the agent will see

```bash
uv run python -m gradflo.tools_server <run-id> --show > .gradflo/show.json
uv run python -c "import json; print(json.dumps(json.load(open('.gradflo/show.json'))['describe_model'], indent=1))"
```

The whole output is long, because it repeats every input for three tools. The second command prints the part to read. In it, check these with the user before you connect anything:

| Look at | If it says | Do |
|---|---|---|
| `predicts` | what the data is, from the notes in `train.py` | Check that it is the data the user thinks it is. The templates come with sample data, and a model trained on that says nothing about the user's own cases. |
| `notes` | inputs were checked for type only | `load_data` no longer gives the data this run used. Restore it or train again. Without this there are no range checks and no uncertainty range. |
| `inputs[].unit` | `null` | Ask for the unit (step 4) if the input is a measured amount. Until it is recorded, a wrong unit is only caught when the number looks odd. Counts and yes/no inputs need no unit, but ask what "yes" means if it is not obvious. |
| `inputs[].seen_in_training` | a range narrower than the cases the user has in mind | Say so. Outside it the model knows nothing, and tree models give the same answer for every value past the edge. |
| `does_not` | the meaning of class numbers is not recorded | Ask what each class means. With the answer, set `CLASS_NAMES` in `train.py`, in class order. If the dataset itself names its classes, tell the user what it says and offer to add it. |
| `uncertainty` | a `caution`, or `available` is false | Pass it on. After a sweep the range is a little too narrow, because the winner was picked on the same rows. |
| `test_metrics` | a score the user would not act on | Say so. A tool does not make a weak model better. |

### 4. Record what the data cannot say

Ask the user for units, hard limits and what the model must not be used for. **Never fill these in from a guess**, not even an obvious one: a wrong unit here makes every later check confirm the mistake. What the project's own files state in words is not a guess, but tell the user where you took it from. Leave out what nobody knows. Write the answers to `model_tool.toml` next to `train.py`:

```toml
predicts = "delivery time"
unit = "minutes"
description = "One line about the data and the model."
not_for = "Do not use it for deliveries outside the city."

[units]
distance = "km"

[limits]
distance = [0, 60]
```

Every key is optional. Names under `[units]` and `[limits]` must be the model's input names. Limits replace the automatic refusal limits for that column and need both ends, so ask for the missing one. A limit wider than the training data does not make the model good out there: those calls are answered with a warning. Run `--show` again to see the result.

### 5. Connect the agent

```bash
uv run python -m gradflo.tools_server <run-id> --config
```

This prints the `mcpServers` entry for an MCP client. For Claude Code it goes in `.mcp.json` in the folder where the agent works. If that file exists, **add the entry to it** and keep the others. The paths are for this computer only. gradflo's `.gitignore` does not cover `.mcp.json`, so take care not to commit the entry for other people.

The client starts the server itself. The user has to start a new session and approve the server, which is named after the project's folder. In Claude Code, `claude mcp list` should show it as pending approval, which proves that the file is read.

The entry points at one run. After training again, change the run ID, or use a registered model (`models:/<name>@<alias>`) in its place.

### 6. Prove it works

You do not need a new session for this. `scripts/call_tool.py` in this skill's folder starts the server from the configuration file and makes one call. Run it from the project with `uv run`, because it uses the `mcp` package that comes with gradflo. Every call is logged, so mark each `predict` with a `reference`:

```bash
uv run python <this-skill>/scripts/call_tool.py .mcp.json <server> describe_model
uv run python <this-skill>/scripts/call_tool.py .mcp.json <server> predict '{"inputs": {"distance": 14.5, "vehicle": "van"}, "units": {"distance": "km"}, "reference": "setup-test"}'
```

`units` is required for every input that has a unit in `model_tool.toml`, and must be left out for the others.

To print a real row that the model was not trained on, with its real outcome (if the run changed `test_size` or `seed`, give `load_data` the same):

```bash
uv run python -c "from train import load_data; _, X, _, y = load_data(); print(X.head(1).to_json(orient='records'), y.iloc[0])"
```

1. `describe_model` answers.
2. `predict` with that row. Expect `answered`. If you know the real outcome, report it next to the prediction, also when the range missed it.
3. The same row with one input left out. Expect `refused`, with that input named in `problems`.

Tell the user what came back for each. If the third call is not refused for that reason, do not call the setup done. Say that the new session and its approval are still theirs to do.

## Use the tools

### Before a prediction

1. Call `describe_model` once. Read what the model predicts, what it must not be used for, and each input's unit and range.
2. Take every value from a source: the user, a file, a record. Note where each came from.
3. Match each value to its column by meaning, not by order. The checks **cannot see** two swapped columns when both values look ordinary, or a wrong unit you state as the right one. That part is yours.
4. Under `units`, say the unit your source gives. Do not copy the unit the tool expects.

### Read `status` before the number

| `status` | What it means | Do |
|---|---|---|
| `answered` | The input looks like the training data | Give the prediction with its range |
| `answered_with_warnings` | An input is unlike the training data, or the inputs do not fit together | Give the warning **with** the number, say there is no uncertainty range, and check the named inputs at their source |
| `refused` | The input could not be read safely | Follow the next section |
| `failed` | The model or the log broke | Give the problem to the project's owner. Do not work around it |

### When a call is refused

A refusal is an answer: the model cannot say anything about this case as given. Read `problems`, then do one of these:

- **You misread the source.** Look again. If the source really has another value, send that.
- **Another unit, and the source states which.** Convert it, send the converted value with its unit, and tell the user you converted it, with both numbers.
- **The unit is not stated, a value is missing, or a category is unknown.** Ask the user. If they do not know, stop: there is no prediction for this case. Give the others and leave this one empty.

The same holds when you can see from `describe_model` that a call would be refused. Working round it before you call is the same mistake, and it leaves no refusal in the log.

Never do any of these to get a number, not even with a note that says you did:

- Change, round, clip or rescale a value because it would then pass.
- Fill a gap with a typical, average, zero or made-up value. `typical` in `describe_model` is not a default.
- Pick the closest known category for an unknown one. A cargo bike is not a "bike" until the user says so.
- Try variations with `check_input` until one passes. It is there to check real values.
- Go round the tool: loading the model in Python, calling a `gradflo deploy` endpoint, or loosening `model_tool.toml`.

If the user tells you to use an assumed value, that is their choice. Say in the answer which value was assumed and by whom. You can offer a what-if ("between 1 and 10 kg it would say 94 to 101 minutes") over a span they give you. Label it as a what-if, not as the prediction.

Tell the user plainly: "The model gave no prediction, because `<problem>`. I need `<what>` to try again."

### Report a prediction

Give, in this order:

1. The prediction, in its unit or with the class's meaning. Never guess what a class number means.
2. The range. `low` to `high` holds the true value for about 90% of cases like the training data. It is not a promise about this one. If `possible_classes` lists more than one, say that the model cannot decide between them.
3. Every warning, and any value that was converted or assumed.
4. The `prediction_id`, so it can be traced. Pass your own case ID as `reference` if real outcomes will be matched later.

`explain_prediction` says which inputs moved the model's answer. It does **not** say what causes the outcome or what to change in real life. If its `caution` is filled in, do not present the effects as the reasons.

A prediction is an estimate, not a decision. Do not act on it in a way that affects a person or spends money without the user.

### Know what is kept

Every call is written to `.gradflo/tool_calls.jsonl` with its input values, refusals too. Tell the user before you send personal data. The file is never cleaned up.
