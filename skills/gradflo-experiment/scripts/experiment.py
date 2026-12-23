"""Compare two setups of a gradflo project's train.py on the same seeds.

Copy this file next to train.py, fill in the block below, and commit it before
the first run. It needs `uv run gradflo start` running and MLFLOW_TRACKING_URI
set to the address that prints.

    uv run python experiment.py check      is the measurement any good? (first)
    uv run python experiment.py small      a few seeds, to see whether to go on
    uv run python experiment.py full       the seeds that decide
    uv run python experiment.py report     count the runs and show their settings

Scores are read back from MLflow, not from this process. A finished run is
reused, so an interrupted experiment continues where it stopped.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import logging
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import mlflow
import train as project

# ------------------------------------------------------------ fill this in ---

NAME = "boosting-vs-logreg"        # letters, digits and dashes
QUESTION = "Does logistic regression beat boosting on this data?"
BASELINE = {"model": "boosting"}   # arguments of train() in train.py
VARIANT = {"model": "logreg"}      # change one thing
BROKEN = {"model": "boosting", "n_estimators": 1, "learning_rate": 0.01}  # must lose
METRIC = "roc_auc"
HIGHER_IS_BETTER = True
MINIMUM = 0.005                    # the smallest difference worth acting on
SMALL_SEEDS = range(0, 3)
FULL_SEEDS = range(100, 110)       # not used while choosing the variant
WINS_NEEDED = 9                    # of the full seeds
MAX_MINUTES = 15                   # of training, over the whole experiment

# ----------------------------------------------------------------------------

logging.getLogger("mlflow").setLevel(logging.ERROR)
client = mlflow.MlflowClient()
counts = Counter()


def code_version() -> str:
    """Changes with train.py or the libraries, so old results are not mixed with new ones."""
    folder = Path(project.__file__).parent
    files = [f for f in (Path(project.__file__), folder / "uv.lock") if f.is_file()]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]


def all_runs() -> list:
    """Every run this experiment started, the failed ones included."""
    experiment = client.get_experiment_by_name(project.EXPERIMENT)
    if experiment is None:
        return []
    return list(client.search_runs([experiment.experiment_id],
                                   f"attributes.run_name LIKE '{NAME} | %'", max_results=1000))


def minutes_spent() -> float:
    return sum((r.info.end_time or r.info.start_time) - r.info.start_time
               for r in all_runs()) / 60_000


def score(arm: str, settings: dict, seed: int, repeat: int = 0) -> float:
    """The metric of one run, training it unless MLflow already has it."""
    tags = {"arm": arm, "seed": str(seed), "repeat": str(repeat), "code": code_version(),
            "settings": json.dumps(settings, sort_keys=True)}
    for run in all_runs():
        if run.info.status == "FINISHED" and tags.items() <= run.data.tags.items():
            counts["read back"] += 1
            return run.data.metrics[METRIC]
    if (spent := minutes_spent()) >= MAX_MINUTES:
        sys.exit(f"Stopped: {spent:.1f} minutes of training are used up, of {MAX_MINUTES}. The "
                 "experiment is not finished, so there is no result.")
    with contextlib.redirect_stdout(io.StringIO()):  # train() and MLflow print for every run
        run_id = project.train(**settings, seed=seed, run_name=f"{NAME} | {arm} seed={seed}")
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
    counts["new"] += 1
    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or METRIC not in run.data.metrics:
        sys.exit(f"Run {run_id} is {run.info.status} and has no usable {METRIC}.")
    return run.data.metrics[METRIC]


def compare(name: str, settings: dict, seeds: range) -> list[float]:
    """Print both arms seed by seed. Positive differences favour `name`."""
    sign, rows = 1 if HIGHER_IS_BETTER else -1, []
    print(f"\nbaseline: {BASELINE}\n{name}: {settings}")
    print(f"{'seed':>6} {'baseline':>10} {name:>10} {'better by':>10}")
    for seed in seeds:
        base, other = score("baseline", BASELINE, seed), score(name, settings, seed)
        rows.append((base, other, sign * (other - base)))
        print(f"{seed:>6} {base:>10.4f} {other:>10.4f} {rows[-1][2]:>+10.4f}", flush=True)
    if len(rows) > 1 and len(set(rows)) == 1:
        sys.exit("Every seed gave the same scores, so this is one test and not several. Let the "
                 "seed choose the test rows in load_data.")
    means = [statistics.mean(column) for column in zip(*rows)]
    print(f"{'mean':>6} {means[0]:>10.4f} {means[1]:>10.4f} {means[2]:>+10.4f}")
    return [row[2] for row in rows]


def check() -> int:
    seed = SMALL_SEEDS[0]
    same = score("baseline", BASELINE, seed) == score("baseline", BASELINE, seed, repeat=1)
    print(f"The same seed twice gives the same score: {'yes' if same else 'NO'}")
    differences = compare("broken", BROKEN, SMALL_SEEDS)
    caught = all(d < 0 for d in differences) and -statistics.mean(differences) >= MINIMUM
    print(f"\nThe broken setup is caught: {'yes' if caught else 'NO'}")
    if same and caught:
        print("The measurement works. Next: small")
        return 0
    print("Do not go on. Fix the measurement first.")
    return 1


def small() -> int:
    differences = compare("variant", VARIANT, SMALL_SEEDS)
    print(f"\nThe difference itself moves by {max(differences) - min(differences):.4f} between "
          f"seeds. Your minimum is {MINIMUM}.\nThis is too few seeds to decide anything."
          + (" No seed reached your minimum, so stopping here is reasonable."
             if max(differences) < MINIMUM else ""))
    return 0


def full() -> int:
    differences = compare("variant", VARIANT, FULL_SEEDS)
    n, mean = len(differences), statistics.mean(differences)
    wins, losses = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
    print(f"\n{QUESTION}\nThe variant won on {wins} of {n} seeds and lost on {losses}. "
          f"Mean difference {mean:+.4f}, smallest worth acting on {MINIMUM}.")
    if wins >= WINS_NEEDED and mean >= MINIMUM:
        print("Result: the variant is better, on this data and at these settings.")
    elif losses >= WINS_NEEDED and -mean >= MINIMUM:
        print("Result: the variant is worse, on this data and at these settings.")
    else:
        print("Result: no clear difference. That is not the same as equally good.")
    return 0


def report() -> int:
    small_and_full = len(set(SMALL_SEEDS) | set(FULL_SEEDS))
    planned = {"baseline": small_and_full + 1, "variant": small_and_full,
               "broken": len(SMALL_SEEDS)}
    runs, current = all_runs(), code_version()
    for arm, settings in (("baseline", BASELINE), ("variant", VARIANT), ("broken", BROKEN)):
        mine = [r for r in runs if r.data.tags.get("arm") == arm
                and r.data.tags.get("code") == current
                and r.data.tags.get("settings") == json.dumps(settings, sort_keys=True)]
        done = sum(r.info.status == "FINISHED" for r in mine)
        logged = sorted({", ".join(f"{k}={v}" for k, v in sorted(r.data.params.items())
                                   if k != "seed") for r in mine})
        print(f"{arm}: {done} finished of {planned[arm]} planned")
        for line in logged:
            print(f"  logged settings: {line}")
        runs = [r for r in runs if r not in mine]
    states = Counter(r.info.status for r in runs)
    print("Other runs under this name (failed, or from older code or settings): "
          + (", ".join(f"{n} {state}" for state, n in states.items()) or "none"))
    print(f"Training time used: {minutes_spent():.1f} of {MAX_MINUTES} minutes")
    return 0


if __name__ == "__main__":
    steps = {"check": check, "small": small, "full": full, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        sys.exit("Set MLFLOW_TRACKING_URI to the address `uv run gradflo start` prints. Without "
                 "it, the runs land outside the project's MLflow.")
    if unknown := (set(BASELINE) | set(VARIANT) | set(BROKEN)) - set(
            inspect.signature(project.train).parameters):
        sys.exit(f"train() in train.py has no argument {', '.join(sorted(unknown))}.")
    if BASELINE in (VARIANT, BROKEN):
        sys.exit("BASELINE must differ from VARIANT and from BROKEN.")
    code = steps[sys.argv[1]]()
    if counts:
        print(f"\nRuns: {counts['new']} new, {counts['read back']} read back from MLflow.")
    sys.exit(code)
