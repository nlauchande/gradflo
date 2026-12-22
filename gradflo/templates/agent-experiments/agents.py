"""Run one coding agent, headless, in a folder, and read what it reports.

Every agent is a command that takes the prompt on standard input, works in the
current folder and prints one JSON event per line, in the format of
`claude -p --output-format stream-json`. `fake_agent.py` prints the same
format, so the rest of the template does not know which one ran.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

WINDOWS = os.name == "nt"
KINDS = ("fake", "claude", "command")
GRACE_SECONDS = 15  # for an agent to wind down and report its cost when time is up

# What a run can end as. The first five are results and count in the comparison.
COMPLETED, FAILED, TIMED_OUT, OVER_BUDGET = "completed", "failed", "timed_out", "over_budget"
REJECTED = "rejected"  # the arm's gate still said no when its attempts or money ran out
# These say nothing about the setup being tested, so the run is made again:
UNAVAILABLE = "unavailable"  # no model could be reached (not signed in, usage limit, outage)
INTERRUPTED = "interrupted"  # the experiment itself was stopped
COUNTED = (COMPLETED, FAILED, TIMED_OUT, OVER_BUDGET, REJECTED)


@dataclass
class AgentConfig:
    kind: str = "fake"
    model: str = ""  # an arm can set its own model, args and max_usd_per_run
    args: list[str] = field(default_factory=list)
    command: list[str] = field(default_factory=list)
    timeout_seconds: float = 900
    max_usd_per_run: float = 0.5


@dataclass
class Outcome:
    state: str
    seconds: float
    cost_usd: float | None = None  # None when the agent died before reporting it
    tokens: dict[str, int] = field(default_factory=dict)
    turns: int | None = None
    tool_calls: int = 0
    permission_denials: int = 0
    model: str = ""
    agent_version: str = ""
    error: str = ""


def command(config: AgentConfig, *, seed: str, take: int = 1) -> list[str]:
    """The command line for one call. Only the fake agent is told which run it is."""
    if config.kind == "fake":
        script = Path(__file__).with_name("fake_agent.py")
        return [sys.executable, str(script), "--seed", seed, "--take", str(take),
                "--model", config.model or "fake-small", "--max-usd", str(config.max_usd_per_run), *config.args]
    if config.kind == "command":
        return [*config.command, *config.args]
    return [
        shutil.which("claude") or "claude", "-p",
        "--output-format", "stream-json", "--verbose",
        "--model", config.model,
        "--max-budget-usd", str(config.max_usd_per_run),
        # Use the guidance in the workspace, not the settings, skills and MCP
        # servers of whoever is running the experiment.
        "--setting-sources", "project", "--strict-mcp-config",
        "--no-session-persistence",
        *config.args,
    ]


def version(config: AgentConfig) -> str:
    if config.kind == "fake":
        return "fake-1"
    program = "claude" if config.kind == "claude" else config.command[0]
    path = shutil.which(program)
    if path is None:
        raise FileNotFoundError(f"{program} is not installed or not on the PATH.")
    if config.kind == "command":
        return ""
    result = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60,
                            stdin=subprocess.DEVNULL)
    return result.stdout.strip().split(" ")[0]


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
    env.update(PYTHONUTF8="1", DISABLE_AUTOUPDATER="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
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
    """Call the agent once. Ends in one of the states above; never raises for
    anything the agent does. On Ctrl-C the agent is stopped and the outcome
    is `interrupted`."""
    timed_out = interrupted = False
    kwargs: dict = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS
                    else {"start_new_session": True})
    prompt_file = transcript.with_name("prompt.txt")
    prompt_file.write_text(prompt, encoding="utf-8", newline="\n")
    started = time.monotonic()
    with prompt_file.open("rb") as stdin, transcript.open("wb") as out, stderr.open("wb") as err:
        try:
            proc = subprocess.Popen(command(config, seed=seed, take=take), cwd=workspace, stdin=stdin,
                                    stdout=out, stderr=err, env=clean_env(), **kwargs)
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

    outcome = read_outcome(read_events(transcript), proc.returncode, config.kind)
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


# ------------------------------------------------------- reading transcripts ---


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


def _tokens(usage: dict) -> dict[str, int]:
    """Token counts from an API usage block. Input includes what came from the cache."""
    read = usage.get("cache_read_input_tokens") or 0
    written = usage.get("cache_creation_input_tokens") or 0
    given = (usage.get("input_tokens") or 0) + read + written
    output = usage.get("output_tokens") or 0
    return {"input": given, "cached": read, "output": output, "total": given + output}


def _add(counts: list[dict[str, int]]) -> dict[str, int]:
    return {name: sum(c[name] for c in counts) for name in ("input", "cached", "output", "total")}


def _model_messages(events: list[dict]) -> list[dict]:
    """Assistant messages that came from a model. An error is shown as a
    message from the model `<synthetic>`."""
    return [e["message"] for e in events if e.get("type") == "assistant"
            and isinstance(e.get("message"), dict) and e["message"].get("model") != "<synthetic>"]


def read_outcome(events: list[dict], returncode: int, kind: str = "claude") -> Outcome:
    """What one run cost and how it ended, from its events and exit code."""
    init = next((e for e in events if e.get("subtype") == "init"), {})
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    messages = _model_messages(events)

    per_model = (result or {}).get("modelUsage") or {}
    if per_model:  # includes subagents
        tokens = _add([_tokens({
            "input_tokens": m.get("inputTokens"), "output_tokens": m.get("outputTokens"),
            "cache_read_input_tokens": m.get("cacheReadInputTokens"),
            "cache_creation_input_tokens": m.get("cacheCreationInputTokens"),
        }) for m in per_model.values()])
    elif result and result.get("usage"):
        tokens = _tokens(result["usage"])
    else:  # no final report: add up the messages, one count per message
        usage = {m.get("id"): m.get("usage") or {} for m in messages}
        tokens = _add([_tokens(u) for u in usage.values()]) if usage else {}

    denials = (result or {}).get("permission_denials") or []
    models = sorted(per_model) or sorted({m["model"] for m in messages if m.get("model")})
    outcome = Outcome(
        COMPLETED, 0.0, tokens=tokens,
        cost_usd=(result or {}).get("total_cost_usd"),
        turns=(result or {}).get("num_turns"),
        tool_calls=sum(1 for m in messages for b in m.get("content") or []
                       if isinstance(b, dict) and b.get("type") == "tool_use"),
        permission_denials=len(denials),
        model=", ".join(models) or init.get("model", ""),
        agent_version=init.get("claude_code_version", ""),
    )

    reached_model = bool(messages) or bool(tokens.get("total"))
    failed = returncode != 0 or (result or {}).get("is_error") or (
        result is None and kind != "command")
    if not failed:
        return outcome
    if result:
        outcome.error = str(result.get("result") or "; ".join(map(str, result.get("errors") or []))
                            or result.get("subtype", ""))[:500]
    status = (result or {}).get("api_error_status")
    api_error = (result or {}).get("terminal_reason") == "api_error" or status is not None
    if (result or {}).get("subtype") == "error_max_budget_usd":
        outcome.state = OVER_BUDGET
    elif kind != "command" and not reached_model:
        outcome.state = UNAVAILABLE
        outcome.cost_usd = outcome.cost_usd or 0.0
    elif api_error and status not in (400, 413):  # those two are about what the agent sent
        outcome.state = UNAVAILABLE
    else:
        outcome.state = FAILED
    return outcome


def _time_ns(event: dict) -> int | None:
    try:
        moment = datetime.fromisoformat(str(event["timestamp"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None
    return int(moment.timestamp() * 1e9)


def read_steps(events: list[dict], start_ns: int, end_ns: int) -> list[dict]:
    """The model messages and tool calls of a run, in order, with start and end
    times. A step that a subagent took has the ID of the tool call that started
    the subagent as its `parent`."""
    results: dict[str, tuple[dict, int]] = {}
    clock = start_ns
    for event in events:
        clock = max(clock, _time_ns(event) or clock)
        content = (event.get("message") or {}).get("content") if event.get("type") == "user" else None
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                results[block.get("tool_use_id", "")] = (block, clock)

    steps = []
    previous = start_ns
    for event in events:
        now = min(max(previous, _time_ns(event) or previous), end_ns)
        message = event.get("message") or {}
        if event.get("type") == "assistant" and message.get("model") != "<synthetic>":
            blocks = [b for b in message.get("content") or [] if isinstance(b, dict)]
            parent = event.get("parent_tool_use_id")
            steps.append({"kind": "model", "name": message.get("model") or "model",
                          "parent": parent, "id": None, "input": None, "output": blocks,
                          "error": False, "start": previous, "end": now})
            for block in blocks:
                if block.get("type") != "tool_use":
                    continue
                answer, finished = results.get(block.get("id", ""), ({}, end_ns))
                steps.append({"kind": "tool", "name": block.get("name") or "tool",
                              "parent": parent, "id": block.get("id"),
                              "input": block.get("input"), "output": answer.get("content"),
                              "error": bool(answer.get("is_error")) or not answer,
                              "start": now, "end": max(now, min(finished, end_ns))})
        previous = now
    return steps
