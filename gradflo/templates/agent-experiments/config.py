"""Reads and checks `experiment.toml`."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from harnesses import HARNESSES, AgentConfig

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


class ExperimentError(Exception):
    """A problem the user can fix; shown as one line."""


@dataclass
class Source:
    """Files that go into a workspace: a folder, or a commit of a git repository."""
    files: Path | None = None
    repo: str = ""
    ref: str = ""
    paths: list[str] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)  # taken out of the workspace first


@dataclass
class Arm:
    name: str
    files: Source
    agent: AgentConfig  # [agent], with this arm's own settings
    gate: Path | None = None  # looks at each attempt and can send it back
    max_attempts: int = 1


@dataclass
class Task:
    name: str
    prompt: Path
    score: Path
    start: Source


@dataclass
class Experiment:
    name: str
    root: Path  # the folder with the .toml file
    repeats: int
    cap_usd: float
    seed: int
    score_timeout_seconds: float
    own_tests: list[str]  # runs the tests the agent wrote, if it was asked for any
    pass_score: float
    close_enough: float | None
    agent: AgentConfig
    arms: dict[str, Arm]
    tasks: dict[str, Task]


def _take(table: dict, allowed: dict, where: str) -> dict:
    """The table's settings, checked, with defaults filled in."""
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ExperimentError(f"{where} has an unknown setting: {', '.join(unknown)}.")
    values = {**allowed, **table}
    missing = sorted(k for k, v in values.items() if v is ...)
    if missing:
        raise ExperimentError(f"{where} needs a value for {', '.join(missing)}.")
    return values


def _source(values: dict, root: Path, where: str) -> Source:
    if values["files"] and values["repo"]:
        raise ExperimentError(f"{where} has both `files` and `repo`. Use one.")
    if bool(values["repo"]) != bool(values["ref"]):
        raise ExperimentError(f"{where} needs `repo` and `ref` together.")
    files = (root / values["files"]).resolve() if values["files"] else None
    if files and not files.is_dir():
        raise ExperimentError(f"{where}: there is no folder {files}.")
    repo = values["repo"]
    if repo and (root / repo).is_dir():
        repo = str((root / repo).resolve())
    for path in (*values["paths"], *values.get("remove", [])):
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ExperimentError(f"{where}: {path} is outside the workspace.")
    return Source(files, repo, values["ref"], values["paths"], values.get("remove", []))


def load(config: str | Path) -> Experiment:
    path = Path(config).resolve()
    if not path.is_file():
        raise ExperimentError(f"There is no file {path}.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ExperimentError(f"{path.name} is not valid TOML: {exc}") from None
    root = path.parent
    top = _take(data, {"name": ..., "repeats": ..., "cap_usd": ..., "seed": 0,
                       "score_timeout_seconds": 120, "own_tests": [], "pass_score": 1.0,
                       "close_enough": None, "agent": {}, "arms": ..., "tasks": ...}, path.name)

    agent = AgentConfig(**_take(top["agent"], asdict(AgentConfig()), "[agent]"))

    def positive(name: str, value) -> None:
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value <= 0):
            raise ExperimentError(f"`{name}` must be more than 0.")

    for name in ("repeats", "cap_usd", "pass_score", "score_timeout_seconds"):
        positive(name, top[name])
    positive("timeout_seconds", agent.timeout_seconds)
    if top["close_enough"] is not None:
        positive("close_enough", top["close_enough"])

    source = {"files": "", "repo": "", "ref": "", "paths": []}
    arms, tasks = {}, {}
    for table in top["arms"]:
        where = f"Arm {table.get('name', '?')}"
        # Another harness has other models and arguments, so it does not get those of [agent].
        same = table.get("harness", agent.harness) == agent.harness
        own = {"harness": agent.harness, "max_usd_per_run": agent.max_usd_per_run,
               **{k: getattr(agent if same else AgentConfig(), k)
                  for k in ("model", "effort", "args", "command")}}
        values = _take(table, {"name": ..., **source, "remove": [], **own, "gate": "",
                               "max_attempts": 3 if table.get("gate") else 1}, where)
        gate = root / values["gate"] if values["gate"] else None
        if gate and not gate.is_file():
            raise ExperimentError(f"{where}: there is no file {gate}.")
        if values["max_attempts"] > 1 and not gate:
            raise ExperimentError(f"{where} has `max_attempts` but no `gate` to ask for another one.")
        positive("max_attempts", values["max_attempts"])
        positive("max_usd_per_run", values["max_usd_per_run"])
        if values["harness"] not in HARNESSES:
            raise ExperimentError(f"{where} has the harness {values['harness']!r}. It can be "
                                  f"{', '.join(HARNESSES)}.")
        if values["harness"] == "command" and not values["command"]:
            raise ExperimentError(f"{where} needs a `command`, here or in [agent].")
        if HARNESSES[values["harness"]].needs_model and not values["model"]:
            raise ExperimentError(f"{where} needs a `model`, here or in [agent], so that every run "
                                  "uses the same one.")
        harness = HARNESSES[values["harness"]]
        if values["effort"] and not harness.takes_effort:
            raise ExperimentError(f"{where} has an `effort`, and the harness {values['harness']} "
                                  "cannot set one.")
        if harness.needs_effort and not values["effort"]:
            raise ExperimentError(f"{where} needs an `effort`, here or in [agent]. Without one "
                                  f"{values['harness']} uses a default that differs from model to model.")
        arms[values["name"]] = Arm(
            values["name"], _source(values, root, where),
            replace(agent, **{k: values[k] for k in own}), gate, int(values["max_attempts"]))
    for table in top["tasks"]:
        where = f"Task {table.get('name', '?')}"
        values = _take(table, {"name": ..., "folder": "", **source}, where)
        folder = root / (values["folder"] or f"tasks/{values['name']}")
        if not values["files"] and not values["repo"] and (folder / "start").is_dir():
            values["files"] = str(folder / "start")
        task = Task(values["name"], folder / "prompt.md", folder / "score.py",
                    _source(values, root, where))
        for file in (task.prompt, task.score):
            if not file.is_file():
                raise ExperimentError(f"{where}: there is no file {file}.")
        tasks[task.name] = task
    for kind, table, found in (("arm", top["arms"], arms), ("task", top["tasks"], tasks)):
        if len(found) != len(table):
            raise ExperimentError(f"Two {kind}s have the same name.")
    for name in (top["name"], *arms, *tasks):
        if not NAME.fullmatch(str(name)):
            raise ExperimentError(f"{name!r}: names can have letters, digits, - and _ only.")
    return Experiment(top["name"], root, int(top["repeats"]), float(top["cap_usd"]), top["seed"],
                      top["score_timeout_seconds"], top["own_tests"], top["pass_score"],
                      top["close_enough"], agent, arms, tasks)
