# Templates

Choose one with `gradflo new <folder> --template <name>`. Each has a script and a notebook, `walkthrough.ipynb`, that uses the same code.

| Template | Problem | Sample data | Extra download |
|---|---|---|---|
| [`regression`](#regression) | Predict a number | 442 diabetes patients, bundled with scikit-learn | None |
| [`classification`](#classification) | Predict one of two classes | 569 breast tumours, bundled with scikit-learn | None |
| [`feature-store`](#feature-store) | Predict late flights from approved features (experimental) | 101,140 flights out of LaGuardia in 2013, in the project | None |
| [`vision`](#vision) | Classify images | FashionMNIST, 70,000 pictures of clothing | The data, 30 MB, and PyTorch, about 5 GB on Linux |
| [`llm`](#llm) | Prompt a language model and score it | 24 support tickets, in the project | The `openai` library |
| [`nursery`](#nursery) | Grow an agent's prompt | Made-up returns requests, in the project | None |
| [`agent-experiments`](#agent-experiments) | Compare coding agent setups | Three small coding tasks, in the project | None |

Each script ends by printing `MLflow run: <run-id>`, except `nursery.py` and `experiment.py`. Options below are for the script, as in `python train.py --model ridge`.

## regression

Script: `train.py`. MLflow experiment: `gradflo-regression`.

| Option | Meaning | Default |
|---|---|---|
| `--model` | `boosting` or `ridge` | `boosting` |
| `--alpha` | Regularisation strength, `ridge` only | 1.0 |
| `--n-estimators` | Number of trees, `boosting` only | 300 |
| `--max-depth` | Depth of each tree, `boosting` only | 3 |
| `--learning-rate` | `boosting` only | 0.05 |
| `--test-size` | Share of rows kept for testing | 0.2 |
| `--seed` | Random seed | 42 |

Logs `rmse`, `mae`, `r2`, `predicted_vs_actual.png` and the model.

## classification

Script: `train.py`. MLflow experiment: `gradflo-classification`.

| Option | Meaning | Default |
|---|---|---|
| `--model` | `boosting` or `logreg` | `boosting` |
| `--alpha` | `logreg` only | 1.0 |
| `--n-estimators` | `boosting` only | 200 |
| `--max-depth` | `boosting` only | 3 |
| `--learning-rate` | `boosting` only | 0.1 |
| `--test-size` | Share of rows kept for testing | 0.2 |
| `--seed` | Random seed | 42 |
| `--sweep` | Train `boosting` with nine combinations of depth and learning rate instead. Prints the run with the best `roc_auc`. Of the other options, only `--seed` applies | Off |

Logs `accuracy`, `f1`, `roc_auc`, `confusion_matrix.png` and the model. Class 0 is malignant and class 1 is benign, so `f1` is about finding benign tumours. A sweep is one parent run, with no model of its own, and nine child runs.

## feature-store

Script: `train.py`. MLflow experiment: `gradflo-feature-store`. Extra files: `features/` and `tables/`.

| Option | Meaning | Default |
|---|---|---|
| `--no-features` | Train on the flight details only, to compare | Use the features |
| `--max-iter` | Number of trees | 100 |
| `--learning-rate` | | 0.1 |
| `--seed` | Random seed | 42 |

Trains on January to October and tests on November and December. Logs `roc_auc`, `average_precision`, `roc_curve.png`, the model and the [feature tags](features.md#what-a-run-records). The landing times in the data are estimates.

## vision

Script: `train.py`. MLflow experiment: `gradflo-vision`.

| Option | Meaning | Default |
|---|---|---|
| `--epochs` | Passes over the data | 3 |
| `--batch-size` | | 128 |
| `--lr` | Learning rate | 0.001 |
| `--limit` | Train on only this many images | All 60,000 |
| `--seed` | Random seed | 42 |

Uses an NVIDIA or Apple GPU if there is one, otherwise the processor. Logs `train_loss`, `val_loss` and `val_accuracy` for each epoch, `accuracy` and the model.

## llm

Script: `evaluate.py`. MLflow experiment: `gradflo-llm`. Extra files: `tickets.csv`, and `fake_llm.py`, which `gradflo check` uses in place of a model.

| Option | Meaning | Default |
|---|---|---|
| `--prompt` | `basic` or `detailed` | `basic` |
| `--model` | The model's name | `LLM_MODEL`, else `llama3.2` |
| `--limit` | Use only the first N tickets | All |

Logs `accuracy`, `unknown_rate`, `seconds_per_ticket`, `prompt.txt`, `predictions.json` and a trace of each call. See [the language model settings](settings.md#language-models).

## nursery

Script: `nursery.py`. MLflow experiments: `gradflo-nursery`, and `gradflo-nursery-practice` for the practice run. Extra files: `desk.py`, `prompts/`, `cases/`, and later `tree.json` and `tree.html`.

`nursery.py` runs only where `MLFLOW_TRACKING_URI` is set, as in a JupyterLab terminal.

| Command | What it does |
|---|---|
| `python nursery.py` | A practice run with a stub in place of every model. Changes nothing in the folder |
| `python nursery.py evals` | Checks that the cases can tell a stub, the agent's model and a stronger one apart |
| `python nursery.py grow` | Seed, then rounds of sprout, prune and harden. Needs `evals` to have passed |
| `python nursery.py seed`, `sprout`, `prune`, `harden` | One stage at a time |
| `python nursery.py tree` | Prints the family tree and writes `tree.html` |
| `python nursery.py graduate` | Signs off the best prompt, as `prompts/graduated.md` |

| Option | For | Meaning | Default |
|---|---|---|---|
| `--variants`, `-n` | `grow`, `sprout` | Variants to write each time | 4 |
| `--rounds` | `grow` | How many times to harden | 2 |
| `--generations` | `grow` | Sprout and prune this many times before each harden | 2 |
| `--unseen` | `grow` | Fresh unseen cases to make between rounds | 30 |

## agent-experiments

Script: `experiment.py`. MLflow experiment: `gradflo-agents-<name>`, with the `name` from `experiment.toml`. Extra files: `experiment.toml`, `tasks/`, `arms/`, `gates/`, the modules `experiment.py` uses, and later `results/`. `fake_agent.py` stands in for a real agent in the example and in `gradflo check`.

| Command | What it does |
|---|---|
| `python experiment.py` | The same as `run` |
| `python experiment.py run [config]` | Makes the runs that are left, then reports |
| `python experiment.py report [config]` | Compares the recorded runs and starts none. Copies to MLflow any run it does not have |

`config` is a settings file. Without it, `experiment.toml` is used.

| Option | For | Meaning | Default |
|---|---|---|---|
| `--cap` | `run` | Spending cap for the whole experiment, in US dollars | `cap_usd` in the settings file |
| `--max-runs` | `run` | Pause after this many runs | No limit |
| `--dry-run` | `run` | Show the plan and the most it can cost, and start nothing | Off |
| `--evaluation-runs` | `report` | Also make an MLflow evaluation run for each setup | Off |
| `--results` | Both | Where to keep the results | `results/` |
| `--json` | Both | Print the answer as one line of JSON, and progress on standard error | Off |

Each agent run is a child run with its score, cost, tokens, time and a trace. The parent run has the report. See [Compare coding agent setups](../how-to/compare-coding-agents.md).
