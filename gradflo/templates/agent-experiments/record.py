"""The record of an experiment on disk. MLflow holds a copy of it."""

from __future__ import annotations

import contextlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import agents
import harnesses
from config import ExperimentError


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Record:
    """`results/<name>/`: plan.json says what is being compared, and runs.jsonl
    has a line when a run starts and another when it ends. Lines are only ever
    added, so nothing is lost if the machine goes away."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.plan_file = folder / "plan.json"
        self.runs_file = folder / "runs.jsonl"
        self.plan: dict = (json.loads(self.plan_file.read_text(encoding="utf-8"))
                           if self.plan_file.exists() else {})

    def save_plan(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        part = self.plan_file.with_suffix(".part")
        part.write_text(json.dumps(self.plan, indent=2) + "\n", encoding="utf-8", newline="\n")
        part.replace(self.plan_file)

    def add(self, line: dict) -> None:
        text = json.dumps(line) + "\n"
        with self.runs_file.open("a+b") as file:
            if file.seek(0, os.SEEK_END):  # finish a line that was cut off
                file.seek(-1, os.SEEK_END)
                text = text if file.read(1) == b"\n" else "\n" + text
            file.write(text.encode())
            file.flush()
            os.fsync(file.fileno())

    def lines(self) -> list[dict]:
        if not self.runs_file.exists():
            return []
        return agents.read_events(self.runs_file)

    def finished(self) -> list[dict]:
        return [line for line in self.lines() if line["event"] == "finished"]

    def unfinished(self) -> list[dict]:
        ended = {(r["arm"], r["task"], r["repeat"], r["take"]) for r in self.finished()}
        return [line for line in self.lines() if line["event"] == "started"
                and (line["arm"], line["task"], line["repeat"], line["take"]) not in ended]

    def counted(self) -> list[dict]:
        """The runs that say something about their arm."""
        return [row for row in self.finished() if row["state"] in harnesses.COUNTED]

    def close_unfinished(self) -> None:
        """A run that was started but never ended was cut off with the machine or
        the process. Write that down; its cost is unknown."""
        for line in self.unfinished():
            self.add({
                **line, "event": "finished", "ended": line["started"], "state": harnesses.INTERRUPTED,
                "error": "the experiment stopped during this run", "score": None, "passed": None,
                "own_tests_passed": None, "checks": {}, "score_error": "", "attempts": 0,
                "attempt_log": [], "cost_usd": None, "cost_counted_usd": line["max_usd"],
                "seconds": 0.0, "total_tokens": None, "input_tokens": None, "cached_tokens": None,
                "output_tokens": None, "reasoning_tokens": None, "turns": 0, "tool_calls": 0,
                "permission_denials": 0,
                "model": "", "agent_version": self.plan["agent_versions"][line["arm"]], "looked_outside": False,
            })

    def spent(self) -> float:
        """Dollars used. A run that ended without saying what it cost counts as
        the most it could have cost."""
        return sum(row["cost_counted_usd"] for row in self.finished()) + sum(r["max_usd"] for r in self.unfinished())

    def run_folder(self, row: dict) -> Path:
        return self.folder / "runs" / f"{row['arm']}.{row['task']}.{row['repeat']}.{row['take']}"

    @contextlib.contextmanager
    def lock(self):
        """One process at a time. The lock goes away with the process."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / ".lock").open("a+b") as file:
            try:
                if os.name == "nt":
                    import msvcrt
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ExperimentError(f"Another process is running the experiment in {self.folder}."
                                      ) from None
            yield
