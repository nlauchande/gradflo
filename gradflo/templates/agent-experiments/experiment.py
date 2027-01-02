"""Agent experiments template: run a coding agent many times and compare setups.

`experiment.toml` names the setups to compare (arms), the tasks, and how many
times to repeat each. An arm can change the model, the files in the workspace,
or both, and can have a gate that sends work back for another attempt. Every
run gets a fresh workspace, is scored by hidden tests that the agent never
sees, and is recorded in MLflow with its cost, tokens, time and a trace.

    python experiment.py                          # run experiment.toml, then report
    python experiment.py run --dry-run            # what would run, and the most it can cost
    python experiment.py run --max-runs 3         # a short pilot
    python experiment.py run --cap 25             # stop before spending more than 25 USD
    python experiment.py report                   # the comparison, from the recorded runs

Run the same command again to continue: finished runs are never repeated. The
example uses a fake agent, so it needs no model and costs nothing.

From Python, or another project:

    from experiment import run
    status = run("experiment.toml", cap_usd=25, max_runs=3)

Everything is written to `results/<name>/` first and copied to MLflow from
there, so committing that folder is enough to continue on another machine.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

import agents
import compare
import harnesses
from config import Arm, Experiment, ExperimentError, Source, Task, load
from record import Record, now
from tracking import Tracker
from workspaces import (Sources, ToolError, ask_gate, digest, git, run_own_tests, score,
                        workspace_for)

HERE = Path(__file__).resolve().parent
QUICK = bool(os.environ.get("GRADFLO_QUICK"))  # `gradflo check`: leave no files behind
QUICK_REPEATS = 2
if QUICK:
    RESULTS = Path(tempfile.mkdtemp(prefix="gradflo-check-results-"))
    atexit.register(shutil.rmtree, RESULTS, ignore_errors=True)
TRIES = 3  # in a row without reaching a model, before giving up

# ------------------------------------------------------------------ the plan ---


def open_experiment(config: str | Path, results: str | Path | None) -> tuple[Experiment, Record]:
    experiment = load(config)
    folder = Path(results or experiment.root / "results")
    if QUICK:
        experiment.repeats = min(experiment.repeats, QUICK_REPEATS)
        folder = Path(results or RESULTS)
    return experiment, Record(folder.resolve() / experiment.name)


def definition(experiment: Experiment, sources: Sources, old: dict | None) -> dict:
    """What must stay the same for runs to be comparable. A branch or tag is
    looked up once; after that the experiment keeps the commit it found."""
    def describe(kind: str, name: str, source: Source) -> dict:
        origin = {"repo": source.repo, "ref": source.ref, "paths": source.paths,
                  "remove": source.remove}
        before = ((old or {}).get(kind) or {}).get(name) or {}
        known = source.repo and all(before.get(k) == v for k, v in origin.items())
        return {**origin, "version": before["version"] if known else sources.pin(source)}

    return {
        "timeout_seconds": experiment.agent.timeout_seconds,
        "seed": experiment.seed, "own_tests": experiment.own_tests,
        "pass_score": experiment.pass_score, "close_enough": experiment.close_enough,
        "arms": {n: {**describe("arms", n, a.files), "harness": a.agent.harness,
                     "command": a.agent.command, "model": a.agent.model,
                     "args": a.agent.args, "max_usd_per_run": a.agent.max_usd_per_run,
                     "max_attempts": a.max_attempts, "gate": digest(a.gate) if a.gate else ""}
                 for n, a in experiment.arms.items()},
        "tasks": {n: {**describe("tasks", n, t.start), "prompt": digest(t.prompt),
                      "score": digest(t.score)} for n, t in experiment.tasks.items()},
    }


def differences(old: dict, new: dict, where: str = "") -> list[str]:
    changed = []
    for key in {**old, **new}:
        name = f"{where}{key}"
        if isinstance(old.get(key), dict) and isinstance(new.get(key), dict):
            changed += differences(old[key], new[key], f"{name}.")
        elif old.get(key) != new.get(key):
            changed.append(name)
    return changed


def installed(experiment: Experiment, made_with: dict[str, str]) -> dict[str, str]:
    """The version of each arm's harness on this machine. It has to be the one
    the arm asks for with `version`, and the one that made the runs so far."""
    found = {}
    for name, arm in experiment.arms.items():
        harness = harnesses.HARNESSES[arm.agent.harness]
        try:
            found[name] = harness.version(arm.agent)
        except FileNotFoundError as exc:
            raise ExperimentError(str(exc)) from None
        asked, before = arm.agent.version, made_with.get(name)

        def install(version: str) -> str:
            command = harness.how_to_install(version)
            return "Install that version" + (f" with `{command}`" if command else "")

        if before is not None and asked not in ("", before):
            raise ExperimentError(
                f"Arm {name} asks for {arm.agent.harness} {asked}, and its runs so far were made "
                f"with {before}. Put `version` back, or give the experiment a new `name`.")
        if before is not None and found[name] != before:
            raise ExperimentError(
                f"The runs of {name} so far were made with {arm.agent.harness} {before}, and this "
                f"machine has {found[name]}. {install(before)}, or give the experiment a new "
                "`name` to start again with this one.")
        if asked and found[name] != asked:
            raise ExperimentError(
                f"Arm {name} asks for {arm.agent.harness} {asked}, and this machine has "
                f"{found[name]}. {install(asked)}, or change `version`.")
    return found


def prepare(experiment: Experiment, record: Record, sources: Sources, *, save: bool) -> None:
    """Write the plan the first time, and check it has not changed after that.
    The version of each harness is part of it: the one found at the first run
    is the one every later run has to be made with. The hidden tests and the
    gates are tried on the workspaces the agent will start with, before any
    money is spent."""
    old = record.plan.get("definition")
    versions = installed(experiment, record.plan.get("agent_versions", {}))
    new = definition(experiment, sources, old)
    if old:
        changed = differences(old, new)
        if changed:
            raise ExperimentError(
                f"{', '.join(changed)} changed after the experiment started, so new runs could not "
                "be compared with the old ones. Undo the change, or give the experiment a new `name`.")
        if experiment.repeats > record.plan["repeats"][-1] and save:
            record.plan["repeats"].append(experiment.repeats)
            record.save_plan()
        return

    start_scores: dict[str, float] = {}
    for name, task in experiment.tasks.items():
        for arm in experiment.arms.values():
            if name in start_scores and not arm.gate:
                continue
            with workspace_for(sources, arm, new["arms"][arm.name]["version"],
                               task, new["tasks"][name]["version"]) as (workspace, _):
                result = score(task, workspace, experiment.score_timeout_seconds)
                error = result["error"]
                try:
                    if arm.gate and not error:
                        ask_gate(arm.gate, workspace, experiment.score_timeout_seconds)
                except ToolError as exc:
                    error = str(exc)
            if error:
                raise ExperimentError(f"On the workspace that {arm.name} starts {name} with: {error}.")
            start_scores.setdefault(name, result["score"])
    record.plan = {
        "id": uuid.uuid4().hex, "name": experiment.name, "created": now(),
        "repeats": [experiment.repeats], "start_scores": start_scores,
        "project_commit": git("-C", str(experiment.root), "rev-parse", "HEAD", check=False).strip(),
        "agent_versions": versions, "definition": new,
    }
    if save:
        record.save_plan()


def schedule(experiment: Experiment, repeats: int) -> list[tuple[str, str, int]]:
    """All runs, in order: every arm on every task once, then again. The order
    within each round is shuffled, so that a slow afternoon or a new version of
    the model does not fall on one arm. The first runs are one task in every arm."""
    order = []
    for repeat in range(1, repeats + 1):
        rng = random.Random(f"{experiment.seed}/{repeat}")
        for task in rng.sample(list(experiment.tasks), len(experiment.tasks)):
            order += [(arm, task, repeat)
                      for arm in rng.sample(list(experiment.arms), len(experiment.arms))]
    return order


# ------------------------------------------------------------------- status ---


def runs_table(record: Record) -> pd.DataFrame:
    """The counted runs, one row each."""
    return pd.DataFrame(record.counted(), columns=list(dict.fromkeys(
        ["arm", "task", "repeat", "state", "attempts", "own_tests_passed", "cost_counted_usd",
         *(m for m, *_ in compare.METRICS)]
        + [k for row in record.counted()[:1] for k in row])))


def status(experiment: Experiment, record: Record, state: str = "", cap_usd: float | None = None) -> dict:
    """Where the experiment stands, as plain data that can be printed as JSON."""
    rows, finished = record.counted(), record.finished()
    repeats = max([experiment.repeats, *record.plan.get("repeats", [])])
    planned = repeats * len(experiment.arms) * len(experiment.tasks)
    states: dict[str, dict[str, int]] = {}
    for row in finished:
        by_arm = states.setdefault(row["arm"], {})
        by_arm[row["state"]] = by_arm.get(row["state"], 0) + 1

    def names(chosen: list[dict]) -> str:
        shown = [f"{r['arm']}/{r['task']}/{r['repeat']}" for r in chosen]
        return ", ".join(shown[:5]) + (f" and {len(shown) - 5} more" if len(shown) > 5 else "")

    models = {arm: sorted({r["model"] for r in rows if r["arm"] == arm and r["model"]})
              for arm in experiment.arms}
    of_arm = {name: arm.agent.harness for name, arm in experiment.arms.items()}
    versions = {harness: sorted({r["agent_version"] for r in rows if of_arm[r["arm"]] == harness
                                 and r["agent_version"]}) for harness in dict.fromkeys(of_arm.values())}
    warnings = []
    for arm, used in models.items():
        if len(used) > 1:
            warnings.append(f"The runs of {arm} used different models: {'; '.join(used)}.")
    for harness, used in versions.items():
        if len(used) > 1:
            warnings.append(f"{harness} was updated during the experiment: {', '.join(used)}.")
    if len(record.plan.get("repeats", [])) > 1:
        raised = " to ".join(map(str, record.plan["repeats"]))
        warnings.append(f"The number of repeats was raised after the start ({raised}). "
                        "Adding runs until a difference shows up makes a false one more likely.")
    for name, value in record.plan.get("start_scores", {}).items():
        if value == 1:
            warnings.append(f"The hidden tests of {name} already pass before the agent starts.")
    for text, chosen in (
        ("The hidden tests gave no score, so these are missing from the comparison",
         [r for r in rows if r["score"] is None]),
        ("The agent mentioned this project's folder, where the hidden tests are. "
         "Read the transcripts of", [r for r in rows if r["looked_outside"]]),
        ("The agent was refused a tool it asked for in",
         [r for r in rows if r["permission_denials"]]),
        ("The agent did not say what it cost, so the most allowed was counted as spent for",
         [r for r in finished if r["cost_usd"] is None]),
    ):
        if chosen:
            warnings.append(f"{text}: {names(chosen)}.")
    done = len({(r["arm"], r["task"], r["repeat"]) for r in rows})
    return {
        "name": experiment.name, "state": state or ("complete" if done >= planned else "partial"),
        "planned": planned, "done": done, "repeats": repeats,
        "spent_usd": round(record.spent(), 6), "cap_usd": cap_usd or experiment.cap_usd,
        "pass_score": experiment.pass_score, "close_enough": experiment.close_enough,
        "harnesses": of_arm,
        # What every run of an arm is held to.
        "held_to": {name: {"harness": arm.agent.harness, "model": arm.agent.model,
                           "version": record.plan.get("agent_versions", {}).get(name, "")}
                    for name, arm in experiment.arms.items()},
        "simulated": [n for n, h in of_arm.items() if harnesses.HARNESSES[h].simulated], "models": models, "agent_versions": versions,
        "states": states, "warnings": warnings, "results": str(record.folder),
    }


# --------------------------------------------------------------- the runs ---


def attempt_task(experiment: Experiment, arm: Arm, task: Task, repeat: int, take: int,
                 workspace: Path, folder: Path) -> tuple[str, str, list[dict]]:
    """Let the agent work until the arm's gate accepts the result, or until the
    attempts, the money or the time run out. All the attempts of a run share its
    `max_usd_per_run` and `timeout_seconds`. Each one starts with a new
    conversation in the same workspace, with the feedback added to the task.
    Returns how it ended, the error if any, and a record of each attempt."""
    log: list[dict] = []
    task_text = prompt = task.prompt.read_text(encoding="utf-8")
    limit = arm.agent.max_usd_per_run
    left, began = limit, time.monotonic()
    while True:
        number = len(log) + 1
        here = folder / f"attempt-{number}"
        here.mkdir()
        attempt = {"started": now()}
        outcome = agents.run(
            replace(arm.agent, max_usd_per_run=round(left, 6),
                    timeout_seconds=experiment.agent.timeout_seconds - (time.monotonic() - began)),
            prompt, workspace, here / "transcript.jsonl", here / "stderr.txt",
            seed=f"{arm.name}/{task.name}/{repeat}/{number}", take=take)
        attempt.update(asdict(outcome), ended=now(), gate_passed=None, gate_seconds=0.0,
                       gate_cost_usd=0.0, feedback="")
        log.append(attempt)
        wrong = harnesses.HARNESSES[arm.agent.harness].mismatch(arm.agent, outcome)
        if wrong:  # whatever it did, it cannot be compared with the other runs
            return harnesses.MISMATCHED, wrong, log
        if outcome.state != harnesses.COMPLETED or not arm.gate:
            return outcome.state, outcome.error, log

        asked = time.monotonic()
        try:
            answer = ask_gate(arm.gate, workspace, experiment.score_timeout_seconds)
        except ToolError as exc:  # says nothing about the arm, so the run is made again
            return harnesses.UNAVAILABLE, str(exc), log
        attempt.update(gate_passed=answer["pass"], feedback=answer["feedback"],
                       gate_cost_usd=answer["cost_usd"], gate_seconds=round(time.monotonic() - asked, 3))
        (here / "gate.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")
        if answer["pass"]:
            return harnesses.COMPLETED, "", log
        left -= limit if outcome.cost_usd is None else outcome.cost_usd + answer["cost_usd"]
        if number == arm.max_attempts:
            return harnesses.REJECTED, f"the gate said no {number} times", log
        if left < limit / 10:  # too little to do anything with
            return harnesses.REJECTED, f"the gate said no and {max(left, 0):.3f} USD was left", log
        if time.monotonic() - began >= experiment.agent.timeout_seconds:
            return harnesses.REJECTED, "the gate said no and no time was left", log
        prompt = (f"{task_text}\n\nAn earlier attempt is in this folder. A check sent it back:\n\n"
                  f"{answer['feedback']}\n")


def one_run(experiment: Experiment, record: Record, sources: Sources,
            arm_name: str, task_name: str, repeat: int) -> dict:
    """Make one run, score it and write it down. Returns its row."""
    plan = record.plan["definition"]
    arm, task = experiment.arms[arm_name], experiment.tasks[task_name]
    # Hold the run to the version that the experiment started with.
    arm = replace(arm, agent=replace(arm.agent, version=record.plan["agent_versions"][arm_name]))
    # A run that said nothing about the arm is made again, as the next take.
    take = 1 + sum(1 for line in record.lines() if line["event"] == "started" and
                   (line["arm"], line["task"], line["repeat"]) == (arm_name, task_name, repeat))
    row = {"event": "started", "arm": arm_name, "task": task_name, "repeat": repeat, "take": take,
           "started": now(), "max_usd": arm.agent.max_usd_per_run}
    folder = record.run_folder(row)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    result, own_tests = {"score": None, "checks": {}, "error": ""}, None
    with workspace_for(sources, arm, plan["arms"][arm_name]["version"],
                       task, plan["tasks"][task_name]["version"]) as (workspace, changes):
        row["started"] = now()
        record.add(row)
        state, error, attempts = attempt_task(experiment, arm, task, repeat, take, workspace, folder)
        ended = now()
        (folder / "changes.patch").write_text(changes(), encoding="utf-8", newline="\n")
        if state in harnesses.COUNTED:
            own_tests, printed = run_own_tests(experiment.own_tests, workspace,
                                               experiment.score_timeout_seconds)
            if experiment.own_tests:
                (folder / "own_tests.txt").write_text(printed, encoding="utf-8", newline="\n")
            result = score(task, workspace, experiment.score_timeout_seconds)
            (folder / "score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    def total(name: str) -> int | None:
        known = [a["tokens"][name] for a in attempts if a["tokens"]]
        return sum(known) if known else None

    costs = [a["cost_usd"] for a in attempts]
    transcripts = [(folder / f"attempt-{n}" / "transcript.jsonl").read_text(
        encoding="utf-8", errors="replace") for n in range(1, len(attempts) + 1)]
    here = str(experiment.root)
    row = {
        **row, "event": "finished", "ended": ended, "state": state, "score": result["score"],
        "passed": None if result["score"] is None else result["score"] >= experiment.pass_score,
        "own_tests_passed": own_tests, "checks": result["checks"], "score_error": result["error"],
        "attempts": len(attempts),
        "cost_usd": None if None in costs else round(
            sum(costs) + sum(a["gate_cost_usd"] for a in attempts), 6),
        "cost_counted_usd": arm.agent.max_usd_per_run if None in costs else round(
            sum(costs) + sum(a["gate_cost_usd"] for a in attempts), 6),
        "seconds": round(sum(a["seconds"] + a["gate_seconds"] for a in attempts), 3),
        "total_tokens": total("total"), "input_tokens": total("input"),
        "cached_tokens": total("cached"), "output_tokens": total("output"),
        "turns": sum(a["turns"] or 0 for a in attempts),
        "tool_calls": sum(a["tool_calls"] for a in attempts),
        "permission_denials": sum(a["permission_denials"] for a in attempts),
        "model": ", ".join(sorted({a["model"] for a in attempts if a["model"]})),
        "main_model": ", ".join(sorted({m for a in attempts for m in a["main_model"].split(", ") if m})),
        "agent_version": next((a["agent_version"] for a in attempts if a["agent_version"]),
                              record.plan["agent_versions"][arm_name]),
        "error": error,
        "looked_outside": any(here in t or json.dumps(here)[1:-1] in t for t in transcripts),
        "attempt_log": attempts,
    }
    record.add(row)
    return row


def write_report(experiment: Experiment, record: Record, current: dict) -> dict:
    """Write runs.csv, report.md, report.json and scores.png next to the record."""
    arms, tasks = list(experiment.arms), list(experiment.tasks)
    table = runs_table(record)
    result = compare.report(current, table, arms, tasks)
    folder = record.folder
    (folder / "report.md").write_text(result["markdown"], encoding="utf-8", newline="\n")
    (folder / "report.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "markdown"}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    rows = record.finished()
    if rows:
        names = [name for name in rows[0] if name not in ("event", "checks", "attempt_log")]
        with (folder / "runs.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, names, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    if len(table):
        compare.figure(table, arms, tasks, simulated=bool(current["simulated"])).savefig(folder / "scores.png", dpi=150)
    return result


def run(config: str | Path = "experiment.toml", *, cap_usd: float | None = None,
        max_runs: int | None = None, results: str | Path | None = None, dry_run: bool = False,
        log=print) -> dict:
    """Run what is left of an experiment, and return where it stands.

    `state` in the answer is one of:
      complete        every run is done
      capped          the next run could go over the spending cap
      paused          `max_runs` were made
      interrupted     stopped with Ctrl-C
      unavailable     the agent could not reach a model, several times in a row
      mismatched      a run was made by another version of the harness, or another
                      model, than the experiment is held to
      scoring_failed  the hidden tests broke; look at them before spending more
      planned         with `dry_run`: nothing was started
    Call it again to continue. `report` in the answer is the comparison so far.
    """
    experiment, record = open_experiment(config, results)
    if shutil.which("git") is None:
        raise ExperimentError("git is not installed.")
    cap = experiment.cap_usd if cap_usd is None else float(cap_usd)
    if not math.isfinite(cap) or cap <= 0:
        raise ExperimentError("The spending cap must be more than 0.")
    sources = Sources(experiment.root)
    limits = {name: arm.agent.max_usd_per_run for name, arm in experiment.arms.items()}

    if dry_run:
        prepare(experiment, record, sources, save=False)
        current = status(experiment, record, "planned", cap)
        done = {(r["arm"], r["task"], r["repeat"]) for r in record.counted()}
        left = [c for c in schedule(experiment, current["repeats"]) if c not in done]
        most = min(sum(limits[arm] for arm, *_ in left), max(0.0, cap - current["spent_usd"]))
        log(f"{len(left)} of {current['planned']} runs to go: {len(experiment.arms)} arms x "
            f"{len(experiment.tasks)} tasks x {current['repeats']} repeats.")
        log(f"At most {most:.2f} USD more, with a cap of {cap:g} USD in all.")
        for name, about in record.plan["definition"]["arms"].items():
            log(f"  arm   {name:<16} {about['version'][:12]:<12}  "
                f"{' '.join(filter(None, [about['harness'], record.plan['agent_versions'][name]]))}, "
                f"{about['model'] or 'default model'}, "
                f"up to {about['max_usd_per_run']:g} USD a run"
                + (f", gate {about['gate']}, up to {about['max_attempts']} attempts"
                   if about["gate"] else ""))
        for name, about in record.plan["definition"]["tasks"].items():
            log(f"  task  {name:<16} {about['version'][:12]:<12}  hidden tests {about['score']}")
        return {**current, "most_usd": round(most, 6), "definition": record.plan["definition"]}

    with record.lock():
        prepare(experiment, record, sources, save=True)
        record.close_unfinished()
        tracker = Tracker(experiment, record)  # before spending, so a wrong address shows now
        tracker.sync()
        repeats = max([experiment.repeats, *record.plan["repeats"]])
        done = {(r["arm"], r["task"], r["repeat"]) for r in record.counted()}
        order = schedule(experiment, repeats)
        todo = [cell for cell in order if cell not in done]
        state, made, out_of_reach, unsynced = "complete", 0, 0, ""
        while todo:
            if max_runs is not None and made >= max_runs:
                state = "paused"
                break
            if record.spent() + limits[todo[0][0]] > cap + 1e-9:
                state = "capped"
                break
            try:
                row = one_run(experiment, record, sources, *todo[0])
            except KeyboardInterrupt:  # between the calls to the agent
                record.close_unfinished()
                state = "interrupted"
                break
            made += 1
            try:
                tracker.sync()
                unsynced = ""
            except Exception as exc:  # the record has the run; it is copied next time
                unsynced = f"{type(exc).__name__}: {exc}"[:300]
                log(f"  Could not copy to MLflow: {unsynced}")
            got = "no score" if row["score"] is None else f"score {row['score']:.2f}"
            cost = "cost unknown" if row["cost_usd"] is None else f"{row['cost_usd']:.3f} USD"
            finished = len(order) - len(todo) + (row["state"] in harnesses.COUNTED)
            log(f"  {finished:>3}/{len(order)}  {row['arm']} / {row['task']} / {row['repeat']}: "
                f"{row['state'].replace('_', ' ')}, {got}, {cost}, {row['seconds']:.0f}s"
                + (f", {row['attempts']} attempts" if row["attempts"] > 1 else "")
                + (f"  ({row['error'].splitlines()[0][:120]})" if row["error"] else ""))
            if row["state"] == harnesses.INTERRUPTED:
                state = "interrupted"
                break
            if row["state"] == harnesses.MISMATCHED:
                state = "mismatched"
                break
            if row["state"] == harnesses.UNAVAILABLE:
                out_of_reach += 1
                if out_of_reach == TRIES:
                    state = "unavailable"
                    break
                continue
            out_of_reach = 0
            todo.pop(0)
            if row["score"] is None:
                state = "scoring_failed"
                log(f"  The hidden tests gave no score: {row['score_error']}")
                break

        result = write_report(experiment, record, status(experiment, record, state, cap))
        where = {"uri": tracker.uri, "experiment": tracker.name,
                 "run_id": tracker.parent, "error": unsynced}
        try:
            tracker.report(result, record.folder)
        except Exception as exc:
            where["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return {**result, "mlflow": where}


def report(config: str | Path = "experiment.toml", *, results: str | Path | None = None,
           evaluation_runs: bool = False) -> dict:
    """The comparison from the recorded runs, without running anything. Also
    copies to MLflow any run it does not have, so it can fill an empty server."""
    experiment, record = open_experiment(config, results)
    if not record.plan:
        raise ExperimentError(f"There are no runs in {record.folder} yet.")
    with record.lock():
        record.close_unfinished()
        tracker = Tracker(experiment, record)
        tracker.sync()
        result = write_report(experiment, record, status(experiment, record))
        tracker.report(result, record.folder)
        where = {"uri": tracker.uri, "experiment": tracker.name,
                 "run_id": tracker.parent, "error": ""}
        if evaluation_runs:
            where["evaluation_runs"] = tracker.evaluation_runs(list(experiment.arms))
        return {**result, "mlflow": where}


NEXT = {
    "complete": "Every run is done.",
    "capped": "Stopped: the next run could go over the cap. Raise it with --cap to continue.",
    "paused": "Paused. Run the same command again to continue.",
    "interrupted": "Interrupted. Run the same command again to continue.",
    "unavailable": "Stopped: the agent could not reach a model. Fix that, then run it again.",
    "mismatched": "Stopped: a run was not made by the version and model the experiment is held "
                  "to, and is left out. See its error in runs.jsonl, fix that, then run it again.",
    "scoring_failed": "Stopped: the hidden tests broke. Look at them before spending more.",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action")
    for name, summary in (("run", "run what is left, then report"),
                          ("report", "compare the recorded runs")):
        p = commands.add_parser(name, help=summary, description=summary.capitalize() + ".")
        p.add_argument("config", nargs="?", type=Path, default=HERE / "experiment.toml")
        p.add_argument("--results", type=Path, help="where to keep results (default: results/)")
        p.add_argument("--json", action="store_true", help="print the answer as one line of JSON")
        if name == "run":
            p.add_argument("--cap", type=float, metavar="USD", help="spending cap for the whole experiment")
            p.add_argument("--max-runs", type=int, metavar="N", help="pause after N runs")
            p.add_argument("--dry-run", action="store_true", help="show the plan and start nothing")
        else:
            p.add_argument("--evaluation-runs", action="store_true",
                           help="also make an MLflow evaluation run for each arm")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:] or ["run"])

    def log(text: str) -> None:  # with --json, only the answer goes to standard output
        print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

    try:
        if args.action == "report":
            result = report(args.config, results=args.results, evaluation_runs=args.evaluation_runs)
        else:
            result = run(args.config, cap_usd=args.cap, max_runs=args.max_runs,
                         results=args.results, dry_run=args.dry_run, log=log)
    except ExperimentError as exc:
        if args.json:
            print(json.dumps({"state": "error", "error": str(exc)}))
        print(f"experiment: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({k: v for k, v in result.items() if k != "markdown"}))
    elif "markdown" in result:
        print("\n" + result["markdown"])
        print(NEXT.get(result["state"], ""))
        print(f"Report: {Path(result['results']) / 'report.md'}")
        print(f"MLflow: {result['mlflow']['uri']}, experiment {result['mlflow']['experiment']}")
    return 0 if result["state"] in ("complete", "partial", "paused", "capped", "planned") else 1


if __name__ == "__main__":
    sys.exit(main())
