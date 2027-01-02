"""Run one coding agent, headless, in a folder: start it with a clean
environment, stop it when its time is up, and keep what it prints.

What is particular to Claude Code, or to another harness, is in `harnesses.py`.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from harnesses import FAILED, HARNESSES, INTERRUPTED, TIMED_OUT, UNAVAILABLE, AgentConfig, Outcome

WINDOWS = os.name == "nt"
GRACE_SECONDS = 15  # for an agent to wind down and report its cost when time is up


def clean_env() -> dict[str, str]:
    """The caller's environment without what would leak into, or out of, a run:
    the MLflow address, this project's virtual environment and, when the
    experiment is itself started from Claude Code, that session's settings.
    How the agent signs in is left alone."""
    sign_in = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_",
               "CLAUDE_CODE_SKIP_")
    env = {}
    for name, value in os.environ.items():
        upper = name.upper()
        if upper.startswith(("MLFLOW_", "GRADFLO_", "VIRTUAL_ENV", "UV_PROJECT", "PYTHON", "OTEL_")):
            continue
        if upper.startswith("CLAUDE") and not upper.startswith(sign_in):
            continue
        if upper in ("OLDPWD", "PWD"):
            continue
        env[name] = value
    if sys.prefix != sys.base_prefix:  # running in a virtual environment
        here = Path(sys.prefix).resolve()
        name = next((n for n in env if n.upper() == "PATH"), "PATH")
        env[name] = os.pathsep.join(
            part for part in env.get(name, "").split(os.pathsep)
            if part and not Path(part).resolve().is_relative_to(here))
    env["PYTHONUTF8"] = "1"
    return env


def _signal(proc: subprocess.Popen, *, force: bool) -> None:
    """Signal the agent and everything still in its process group."""
    if WINDOWS:
        if proc.poll() is not None:
            return
        if force:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except OSError:
                pass
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGINT)
    except (ProcessLookupError, PermissionError):
        pass


def run(config: AgentConfig, prompt: str, workspace: Path, transcript: Path, stderr: Path,
        *, seed: str, take: int = 1) -> Outcome:
    """Call the agent once. Ends in one of the states in `harnesses`; never raises for
    anything the agent does. On Ctrl-C the agent is stopped and the outcome
    is `interrupted`."""
    harness = HARNESSES[config.harness]
    timed_out = interrupted = False
    kwargs: dict = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS
                    else {"start_new_session": True})
    prompt_file = transcript.with_name("prompt.txt")
    prompt_file.write_text(prompt, encoding="utf-8", newline="\n")
    started = time.monotonic()
    with prompt_file.open("rb") as stdin, transcript.open("wb") as out, stderr.open("wb") as err:
        try:
            proc = subprocess.Popen(harness.command(config, seed=seed, take=take), cwd=workspace,
                                    stdin=stdin, stdout=out, stderr=err,
                                    env={**clean_env(), **harness.env}, **kwargs)
        except OSError as exc:
            return Outcome(UNAVAILABLE, 0.0, cost_usd=0.0, error=f"could not start: {exc}")
        try:
            proc.wait(timeout=config.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
        except KeyboardInterrupt:
            interrupted = True
        seconds = time.monotonic() - started
        if timed_out or interrupted:
            _signal(proc, force=False)
            try:
                proc.wait(timeout=GRACE_SECONDS)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                pass
        _signal(proc, force=True)  # also anything the agent left running
        proc.wait()

    outcome = harness.read_outcome(read_events(transcript), proc.returncode)
    outcome.seconds = seconds
    if interrupted:
        outcome.state = INTERRUPTED
    elif timed_out and outcome.state != UNAVAILABLE:
        outcome.state = TIMED_OUT
        outcome.error = f"out of time after {seconds:.0f} seconds"
    if outcome.state in (FAILED, UNAVAILABLE) and not outcome.error:
        tail = stderr.read_text(encoding="utf-8", errors="replace").strip()[-500:]
        outcome.error = tail or f"exit code {proc.returncode}"
    return outcome


def read_events(transcript: Path) -> list[dict]:
    """The JSON events in a transcript. A half-written last line is skipped."""
    events = []
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events
