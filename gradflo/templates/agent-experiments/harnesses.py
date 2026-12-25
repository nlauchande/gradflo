"""The harnesses: the tools that run a model as a coding agent.

Claude Code and Codex are supported. Everything the template knows about a
harness is in its class here: how to start it, and how to read what it prints.
The rest of the template works with an `Outcome` and a list of steps, whichever
harness they came from.

To add one, write a class with the methods of `Harness` and give it a name
in `HARNESSES`. Then an arm can use it with `harness = "<name>"`.
"""

from __future__ import annotations

import json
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
COUNTED = (COMPLETED, FAILED, TIMED_OUT, OVER_BUDGET, REJECTED)


@dataclass
class AgentConfig:
    # An arm can set its own value for all of these but the time limit.
    harness: str = "fake"
    model: str = ""
    effort: str = ""  # how hard the model thinks, for a harness that can set it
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
    model: str = ""
    agent_version: str = ""
    error: str = ""


class Harness:
    """What the template needs from a harness. It is started in the workspace
    with the prompt on standard input, and prints one JSON event per line."""

    env: dict[str, str] = {}  # set for the agent, on top of a clean environment
    needs_model = True  # refuse an arm that leaves the model to the harness's default
    simulated = False  # its results are made up, and the report has to say so
    takes_effort = False  # an arm can set `effort`
    needs_effort = False  # refuse an arm that leaves the effort to the harness's default

    def command(self, config: AgentConfig, *, seed: str, take: int) -> list[str]:
        """The command line for one call. Hold it to `config.max_usd_per_run` if
        the harness can do that, and keep the settings of whoever runs the
        experiment out of it. `seed` and `take` are for the fake agent only."""
        raise NotImplementedError

    def version(self, config: AgentConfig) -> str:
        """The installed version. Raises FileNotFoundError if there is none."""
        raise NotImplementedError

    def efforts(self, config: AgentConfig) -> list[str] | None:
        """The values `effort` can have for the model in `config`, or None if
        the harness cannot say. Asked once, before the first run."""
        return None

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


def _tokens(usage: dict) -> dict[str, int]:
    """Token counts from an API usage block. Input includes what came from the cache."""
    read = usage.get("cache_read_input_tokens") or 0
    written = usage.get("cache_creation_input_tokens") or 0
    given = (usage.get("input_tokens") or 0) + read + written
    output = usage.get("output_tokens") or 0
    return {"input": given, "cached": read, "output": output, "total": given + output}


def _add(counts: list[dict[str, int]]) -> dict[str, int]:
    return {name: sum(c[name] for c in counts) for name in ("input", "cached", "output", "total")}


def _ask(program: str, *args: str) -> str:
    """What an installed program prints for a question such as `--version`."""
    return subprocess.run([_find(program), *args], capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace").stdout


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
    takes_effort = True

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
            *(["--effort", config.effort] if config.effort else []),
            *config.args,
        ]

    def version(self, config):
        return _ask("claude", "--version").strip().split(" ")[0]

    def efforts(self, config):
        return ["low", "medium", "high", "xhigh", "max"]  # as `claude --help` lists them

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


class Codex(Harness):
    """Codex, with `codex exec --json`.

    It reports tokens and no cost, and has no spending limit of its own. So
    every run counts as the most it was allowed, and only the time limit stops
    one. Its events carry no times either: the steps of a trace are in the right
    order, and each gets an equal share of the time the call took.
    """

    needs_effort = True  # the default differs from model to model
    takes_effort = True
    FIRST_WITH_EFFORT = (0, 180, 0)  # `codex exec --effort` came in this version
    # In the message of a failed call: the model could not be reached, or would
    # not serve this account now. Anything else is the agent's own failure.
    SAID = ("agent_message", "reasoning", "error", "todo_list")  # not calls of a tool
    NO_MODEL = ("401", "403", "429", "500", "502", "503", "504", "retry limit", "usage limit",
                "rate limit", "not logged in", "stream disconnected", "error sending request")

    def command(self, config, *, seed, take):
        return [
            shutil.which("codex") or "codex", "exec", "--json",
            "--model", config.model, "--effort", config.effort,
            # The agent may change its workspace and nothing else.
            "--sandbox", "workspace-write", "--skip-git-repo-check",
            # Use the guidance in the workspace, not the settings, rules and
            # memories of whoever is running the experiment.
            "--ignore-user-config", "--ignore-rules", "--no-read-memories", "--ephemeral",
            *config.args,
        ]

    def version(self, config):
        version = _ask("codex", "--version").strip().split(" ")[-1]
        try:
            number = tuple(int(part) for part in version.split("-")[0].split("."))
        except ValueError:
            return version
        if number < self.FIRST_WITH_EFFORT:
            raise FileNotFoundError(
                f"codex {version} cannot set the effort of a scripted run. Update it to "
                f"{'.'.join(map(str, self.FIRST_WITH_EFFORT))} or later.")
        return version

    def efforts(self, config):
        """From the list of models that comes with Codex. It passes any word on
        to the model as it is, so a mistake would otherwise show up only as
        failed runs."""
        try:
            models = json.loads(_ask("codex", "debug", "models", "--bundled"))["models"]
            levels = next(m["supported_reasoning_levels"] for m in models if m["slug"] == config.model)
            return [level["effort"] for level in levels]
        except (ValueError, KeyError, TypeError, StopIteration, OSError, subprocess.SubprocessError):
            return None  # a model it does not list, or a Codex that will not say

    @staticmethod
    def _items(events: list[dict]) -> list[dict]:
        """What the agent said and did, in order, each as it was when it ended."""
        ended = {}
        for event in events:
            item = event.get("item")
            if str(event.get("type", "")).startswith("item.") and isinstance(item, dict):
                ended[item.get("id", len(ended))] = item
        return list(ended.values())

    def read_outcome(self, events, returncode):
        usage = [e.get("usage") or {} for e in events if e.get("type") == "turn.completed"]
        tokens = {}
        if usage:  # the input count includes what came from the cache
            given = sum(u.get("input_tokens") or 0 for u in usage)
            output = sum(u.get("output_tokens") or 0 for u in usage)
            tokens = {"input": given, "cached": sum(u.get("cached_input_tokens") or 0 for u in usage),
                      "output": output, "total": given + output,
                      "reasoning": sum(u.get("reasoning_output_tokens") or 0 for u in usage)}
        items = self._items(events)
        outcome = Outcome(
            COMPLETED, 0.0, tokens=tokens, cost_usd=None,
            tool_calls=sum(1 for item in items if item.get("type") not in self.SAID),
        )
        errors = [str((e.get("error") or {}).get("message") or e.get("message") or "")
                  for e in events if e.get("type") in ("turn.failed", "error")]
        if returncode == 0 and usage and not any(e.get("type") == "turn.failed" for e in events):
            return outcome
        outcome.error = (errors[-1] if errors else "")[:500]
        text = outcome.error.lower()
        if not items and not usage:  # it never got an answer from a model
            outcome.state = UNAVAILABLE
            outcome.cost_usd = 0.0
        elif any(sign in text for sign in self.NO_MODEL):
            outcome.state = UNAVAILABLE
        else:
            outcome.state = FAILED
        return outcome

    def read_steps(self, events, start_ns, end_ns):
        items = self._items(events)
        share = (end_ns - start_ns) // max(len(items), 1)
        steps = []
        for number, item in enumerate(items):
            kind = item.get("type") or "item"
            said = kind in self.SAID
            name = kind
            if kind == "mcp_tool_call":
                name = f"{item.get('server', 'mcp')}.{item.get('tool', 'tool')}"
            given = {k: v for k, v in item.items()
                     if k in ("command", "changes", "arguments", "query", "items")}
            output = item.get("text") if said else (
                item.get("aggregated_output") or item.get("result") or item.get("status"))
            failed = (item.get("status") == "failed" or kind == "error"
                      or item.get("exit_code") not in (None, 0))
            steps.append({"kind": "model" if said else "tool", "name": "codex" if said else name,
                          "parent": None, "id": None if said else str(item.get("id")),
                          "input": None if said else given, "output": output, "error": failed,
                          "start": start_ns + number * share, "end": start_ns + (number + 1) * share})
        return steps


class Fake(ClaudeCode):
    """`fake_agent.py`, a stand-in that prints what Claude Code would."""

    env = {}
    takes_effort = False
    needs_model = False
    simulated = True

    def command(self, config, *, seed, take):
        script = Path(__file__).with_name("fake_agent.py")
        return [sys.executable, str(script), "--seed", seed, "--take", str(take),
                "--model", config.model or "fake-small", "--max-usd", str(config.max_usd_per_run),
                *config.args]

    def version(self, config):
        return "fake-1"


class Command(ClaudeCode):
    """A command of yours. What it prints is read as Claude Code's, and it may
    leave any of it out."""

    needs_model = False
    always_reports = False
    takes_effort = False

    def command(self, config, *, seed, take):
        return [*config.command, *config.args]

    def version(self, config):
        _find(config.command[0])
        return ""


def _find(program: str) -> str:
    path = shutil.which(program)
    if path is None:
        raise FileNotFoundError(f"{program} is not installed or not on the PATH.")
    return path


HARNESSES: dict[str, Harness] = {
    "claude-code": ClaudeCode(),
    "codex": Codex(),
    "fake": Fake(),
    "command": Command(),
}
