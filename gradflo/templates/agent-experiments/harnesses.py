"""The harnesses: the tools that run a model as a coding agent.

Claude Code is the one supported today. Everything the template knows about a
harness is in its class here: how to start it, and how to read what it prints.
The rest of the template works with an `Outcome` and a list of steps, whichever
harness they came from.

To add one, write a class with the four methods of `Harness` and give it a name
in `HARNESSES`. Then an arm can use it with `harness = "<name>"`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# What a run can end as. The first five are results and count in the comparison.
COMPLETED, FAILED, TIMED_OUT, OVER_BUDGET = "completed", "failed", "timed_out", "over_budget"
REJECTED = "rejected"  # the arm's gate still said no when its attempts or money ran out
# These say nothing about the setup being tested, so the run is made again:
UNAVAILABLE = "unavailable"  # no model could be reached (not signed in, usage limit, outage)
INTERRUPTED = "interrupted"  # the experiment itself was stopped
# Another version of the harness, or another model, did the work. The run is
# kept out of the comparison and the experiment stops until that is put right.
MISMATCHED = "mismatched"
COUNTED = (COMPLETED, FAILED, TIMED_OUT, OVER_BUDGET, REJECTED)


@dataclass
class AgentConfig:
    # An arm can set its own value for all of these but the time limit.
    harness: str = "fake"
    version: str = ""  # of the harness. Empty: the one installed when the experiment starts
    model: str = ""
    args: list[str] = field(default_factory=list)
    command: list[str] = field(default_factory=list)  # for the harness "command"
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
    model: str = ""  # every model that was used, helpers and subagents included
    main_model: str = ""  # the ones that did the agent's own turns
    agent_version: str = ""
    error: str = ""


class Harness:
    """What the template needs from a harness. It is started in the workspace
    with the prompt on standard input, and prints one JSON event per line."""

    env: dict[str, str] = {}  # set for the agent, on top of a clean environment
    needs_model = True  # refuse an arm that leaves the model to the harness's default
    simulated = False  # its results are made up, and the report has to say so

    def command(self, config: AgentConfig, *, seed: str, take: int) -> list[str]:
        """The command line for one call. Hold it to `config.max_usd_per_run` if
        the harness can do that, and keep the settings of whoever runs the
        experiment out of it. `seed` and `take` are for the fake agent only."""
        raise NotImplementedError

    def version(self, config: AgentConfig) -> str:
        """The installed version. Raises FileNotFoundError if there is none."""
        raise NotImplementedError

    def how_to_install(self, version: str) -> str:
        """A command that installs that version, if there is one."""
        return ""

    def check_model(self, model: str) -> str:
        """What is wrong with this name for a model, if it does not always mean
        the same model. Empty if it is fine."""
        return ""

    def mismatch(self, config: AgentConfig, outcome: Outcome) -> str:
        """Why this call cannot be compared with the others: it was made by
        another version than `config.version`, or its turns by another model
        than `config.model`. Empty if it can, or if the harness did not say."""
        if config.version and outcome.agent_version and outcome.agent_version != config.version:
            return (f"this run was made by version {outcome.agent_version}, and the experiment "
                    f"is held to {config.version}")
        others = [m for m in outcome.main_model.split(", ")
                  if m and config.model and not same_model(config.model, m)]
        if others:
            return (f"{' and '.join(others)} did this run, and the arm is held to {config.model}")
        return ""

    def read_outcome(self, events: list[dict], returncode: int) -> Outcome:
        """How a call ended and what it used. Leave `cost_usd` as None if the
        harness did not say: the most allowed then counts as spent. A call that
        never reached a model is `unavailable`, so that it is made again."""
        raise NotImplementedError

    def read_steps(self, events: list[dict], start_ns: int, end_ns: int) -> list[dict]:
        """The model messages and tool calls, in order, for the trace. Each has
        `kind` (model or tool), `name`, `input`, `output`, `error`, `start` and
        `end`, the `id` of a tool call, and as `parent` the ID of the tool call
        that started the subagent it belongs to, if any."""
        raise NotImplementedError


def same_model(asked: str, got: str) -> bool:
    """Whether a model's name as reported is the one asked for. A report may
    add a date or the name of a cloud to it, and leaves out an option in square
    brackets such as [1m]."""
    asked, got = (re.sub(r"\[[^\]]*\]$", "", name.strip()) for name in (asked, got))
    if asked not in got:
        return False
    # claude-x-5 is claude-x-5-20261101, but it is not claude-x-5-6.
    rest = got[got.index(asked) + len(asked):]
    return not re.match(r"-\d{1,2}(\D|$)", rest)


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


def _time_ns(event: dict) -> int | None:
    try:
        moment = datetime.fromisoformat(str(event["timestamp"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None
    return int(moment.timestamp() * 1e9)


class ClaudeCode(Harness):
    """Claude Code, with `claude -p --output-format stream-json`."""

    env = {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    always_reports = True  # silence means that something went wrong

    def command(self, config, *, seed, take):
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

    def version(self, config):
        result = subprocess.run([_find("claude"), "--version"], capture_output=True, text=True,
                                timeout=60, stdin=subprocess.DEVNULL)
        return result.stdout.strip().split(" ")[0]

    def how_to_install(self, version):
        return f"npm install -g @anthropic-ai/claude-code@{version}"

    def check_model(self, model):
        # `sonnet` was claude-sonnet-5-5 in Claude Code 2.1.353 and is
        # claude-sonnet-5-6 from 2.1.354. A full name has its numbers in it.
        if any(character.isdigit() for character in model):
            return ""
        return (f"`{model}` is a short name, and Claude Code decides which model it means: a newer "
                "version can pick a newer model. Give the full name, such as claude-sonnet-5-6")

    def read_outcome(self, events, returncode):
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
        # The agent's own turns. A subagent may be given another model by the
        # harness, and so may small jobs such as naming the session.
        own = sorted({e["message"]["model"] for e in events if e.get("type") == "assistant"
                      and isinstance(e.get("message"), dict) and not e.get("parent_tool_use_id")
                      and e["message"].get("model") not in (None, "", "<synthetic>")})
        outcome = Outcome(
            COMPLETED, 0.0, tokens=tokens,
            cost_usd=(result or {}).get("total_cost_usd"),
            turns=(result or {}).get("num_turns"),
            tool_calls=sum(1 for m in messages for b in m.get("content") or []
                           if isinstance(b, dict) and b.get("type") == "tool_use"),
            permission_denials=len(denials),
            model=", ".join(models) or init.get("model", ""),
            # Before its first turn, the model the harness says it will use.
            main_model=", ".join(own) or init.get("model", ""),
            agent_version=init.get("claude_code_version", ""),
        )

        reached_model = bool(messages) or bool(tokens.get("total"))
        silent = result is None and self.always_reports
        if returncode == 0 and not silent and not (result or {}).get("is_error"):
            return outcome
        if result:
            outcome.error = str(result.get("result") or "; ".join(map(str, result.get("errors") or []))
                                or result.get("subtype", ""))[:500]
        status = (result or {}).get("api_error_status")
        api_error = (result or {}).get("terminal_reason") == "api_error" or status is not None
        if (result or {}).get("subtype") == "error_max_budget_usd":
            outcome.state = OVER_BUDGET
        elif self.always_reports and not reached_model:
            outcome.state = UNAVAILABLE
            outcome.cost_usd = outcome.cost_usd or 0.0
        elif api_error and status not in (400, 413):  # those two are about what the agent sent
            outcome.state = UNAVAILABLE
        else:
            outcome.state = FAILED
        return outcome

    def read_steps(self, events, start_ns, end_ns):
        results: dict[str, tuple[dict, int]] = {}
        clock = start_ns
        for event in events:
            clock = max(clock, _time_ns(event) or clock)
            content = (event.get("message") or {}).get("content") if event.get("type") == "user" else None
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    results[block.get("tool_use_id", "")] = (block, clock)

        steps = []
        given: dict[str | None, list] = {}  # what each agent got since its last message
        previous = start_ns
        for event in events:
            now = min(max(previous, _time_ns(event) or previous), end_ns)
            message = event.get("message") or {}
            parent = event.get("parent_tool_use_id")
            if event.get("type") == "user" and message.get("content"):
                given.setdefault(parent, []).append(message["content"])
            if event.get("type") == "assistant" and message.get("model") != "<synthetic>":
                blocks = [b for b in message.get("content") or [] if isinstance(b, dict)]
                steps.append({"kind": "model", "name": message.get("model") or "model",
                              "parent": parent, "id": None, "input": given.pop(parent, None), "output": blocks,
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


class Fake(ClaudeCode):
    """`fake_agent.py`, a stand-in that prints what Claude Code would."""

    env = {}
    needs_model = False
    simulated = True

    def command(self, config, *, seed, take):
        script = Path(__file__).with_name("fake_agent.py")
        return [sys.executable, str(script), "--seed", seed, "--take", str(take),
                "--model", config.model or "fake-small", "--max-usd", str(config.max_usd_per_run),
                *config.args]

    def version(self, config):
        return "fake-1"

    def how_to_install(self, version):
        return ""

    def check_model(self, model):
        return ""


class Command(ClaudeCode):
    """A command of yours. What it prints is read as Claude Code's, and it may
    leave any of it out."""

    needs_model = False
    always_reports = False

    def command(self, config, *, seed, take):
        return [*config.command, *config.args]

    def version(self, config):
        _find(config.command[0])
        return ""

    def how_to_install(self, version):
        return ""

    def check_model(self, model):
        return ""


def _find(program: str) -> str:
    path = shutil.which(program)
    if path is None:
        raise FileNotFoundError(f"{program} is not installed or not on the PATH.")
    return path


HARNESSES: dict[str, Harness] = {
    "claude-code": ClaudeCode(),
    "fake": Fake(),
    "command": Command(),
}
