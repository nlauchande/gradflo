# Security

gradflo is made for one person on their own machine. This page says what that protects, and where it stops.

## What listens, and who can reach it

| Program | Address | Asks for |
|---|---|---|
| JupyterLab | `127.0.0.1:8888` | The token in its address |
| Control panel | `127.0.0.1:8787` | The same token |
| MLflow | `127.0.0.1:5001` | Nothing |
| A model from `gradflo deploy` | `127.0.0.1:5050` | Nothing |
| DuckDB UI, if you start it | `localhost:4213` | Nothing |

`127.0.0.1` means that other machines cannot connect. Other programs and other users on the same machine can. Whoever has JupyterLab's token can run any code as you, so treat the address like a password.

The [container setup](../how-to/run-in-containers.md) also answers only on the machine it runs on. It has no user accounts and no encryption. Put a proxy with both in front of it before you share it.

## What can run code

Loading a model file can run code that is inside it. Only load models you or your team trained. The agent tools load models only from the project's own store, never from a path or an address, but whoever can write to that store can put a model in it.

The agent tools also import your `train.py` and call `load_data`. They do not train. None of the four tools can train, delete, register or deploy.

The `agent-experiments` template lets a coding agent work in a temporary folder, with your user's rights. Your settings in `experiment.toml` decide which commands it may run. Use `bypassPermissions` only in a container or on a machine you can throw away.

Queries in the feature store are locked down. They can read the files named in `features.toml` and nothing else, and cannot write or go online.

## What is kept on disk

- `.gradflo/tool_calls.jsonl` has every input value that an agent sent to your model. Nothing cleans it up.
- `.gradflo/` has your runs, and models can hold traces of the data they learned from.
- `.env` has your keys.

All of these are in the project's `.gitignore`, and so is `data/`.

## What leaves your machine

- uv downloads libraries, and templates may download sample data.
- The `llm` template sends your examples to whatever `LLM_BASE_URL` names. The default is on your machine.
- The `nursery` template sends your prompts and cases to Anthropic, through Claude Code.
- The `agent-experiments` template lets Claude Code work on your tasks, so it sends Anthropic the prompts and whatever files the agent reads. The example's fake agent sends nothing.
- The DuckDB UI loads its page from `ui.duckdb.org`.
- MLflow may send usage data to its makers. `MLFLOW_DISABLE_TELEMETRY=true` in `.env` turns that off. The agent tools turn it off themselves.
