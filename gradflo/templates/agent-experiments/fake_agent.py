"""A stand-in for a coding agent, for testing only.

It prints the same events as `claude -p --output-format stream-json`, writes a
ready-made answer to the task, and costs nothing (the dollars it reports are
made up). The same `--seed` always gives the same run. The model `fake-large`
is right more often than `fake-small` and costs four times as much, and either
is right more often when the workspace has a CLAUDE.md that says "edge cases",
so the example experiment has real differences to find.

`--outcome <seed>=<how>` makes one call go wrong, to test what happens then:
crash, hang, hang-hard (ignores being asked to stop) or offline. With "-once"
at the end it happens the first time only, and not when the run is made again.
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# For each task: the file to write, and answers from right to wrong.
ANSWERS = {
    "slugify": ("slug.py", [
        "import re\n\n\ndef slugify(text):\n"
        "    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n",
        "def slugify(text):\n    return '-'.join(text.lower().split())\n",
        "def slugify(text):\n    return text.replace(' ', '-')\n",
    ]),
    "median": ("stats.py", [
        "def median(values):\n    if not values:\n        raise ValueError('no values')\n"
        "    ordered = sorted(values)\n    middle = len(ordered) // 2\n"
        "    if len(ordered) % 2:\n        return ordered[middle]\n"
        "    return (ordered[middle - 1] + ordered[middle]) / 2\n",
        "def median(values):\n    ordered = sorted(values)\n    middle = len(ordered) // 2\n"
        "    if len(ordered) % 2:\n        return ordered[middle]\n"
        "    return (ordered[middle - 1] + ordered[middle]) / 2\n",
        "def median(values):\n    return sorted(values)[len(values) // 2]\n",
    ]),
    "duration": ("duration.py", [
        "import re\n\n\ndef seconds(text):\n"
        "    if not re.fullmatch(r'(\\d+h)?(\\d+m)?(\\d+s)?', text) or not text:\n"
        "        raise ValueError(text)\n    size = {'h': 3600, 'm': 60, 's': 1}\n"
        "    return sum(int(n) * size[u] for n, u in re.findall(r'(\\d+)([hms])', text))\n",
        "import re\n\n\ndef seconds(text):\n    size = {'h': 3600, 'm': 60, 's': 1}\n"
        "    return sum(int(n) * size[u] for n, u in re.findall(r'(\\d+)([hms])', text))\n",
        "def seconds(text):\n    return int(text[:-1]) * 60\n",
    ]),
}
# The chance of each answer, by model: without guidance, and with it.
CHANCES = {"fake-small": ((0.15, 0.35, 0.50), (0.50, 0.20, 0.30)),
           "fake-large": ((0.75, 0.20, 0.05), (0.85, 0.12, 0.03))}
# The agent also writes a test, from the example in the prompt. It catches the
# worst answer and misses what the second-best one gets wrong.
TESTS = {"slugify": ("slug", "slug.slugify('Hello World')", "'hello-world'"),
         "median": ("stats", "stats.median([1, 2, 3, 4])", "2.5"),
         "duration": ("duration", "duration.seconds('1h30m')", "5400")}


def emit(event: dict) -> None:
    print(json.dumps({**event, "timestamp": datetime.now(timezone.utc).isoformat()}), flush=True)


def report(model: str, *, cost: float, tokens: tuple[int, int], text: str = "", **extra) -> None:
    emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
          "result": text, "total_cost_usd": round(cost, 6), "api_error_status": None,
          "terminal_reason": "completed", "permission_denials": [],
          "modelUsage": {model: {"inputTokens": tokens[0], "outputTokens": tokens[1]}}
          if sum(tokens) else {}, **extra})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", required=True, help="arm/task/repeat/attempt")
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--model", choices=sorted(CHANCES), default="fake-small")
    parser.add_argument("--max-usd", type=float, default=1.0)
    parser.add_argument("--outcome", action="append", default=[], metavar="SEED=HOW")
    args = parser.parse_args()
    how = dict(o.split("=", 1) for o in args.outcome).get(args.seed, "ok")

    prompt = sys.stdin.read()
    task = next((name for name, (file, _) in ANSWERS.items() if file in prompt), None)
    if task is None:
        sys.exit("The fake agent only knows the example tasks. Set `harness` in experiment.toml "
                 "to run a real agent.")
    guidance = Path("CLAUDE.md")
    guided = guidance.exists() and "edge cases" in guidance.read_text(encoding="utf-8")
    rng = random.Random(args.seed)
    session = str(uuid.UUID(int=rng.getrandbits(128)))
    emit({"type": "system", "subtype": "init", "session_id": session, "model": args.model,
          "claude_code_version": "fake-1"})

    if how.endswith("-once"):
        how = how.removesuffix("-once") if args.take == 1 else "ok"
    if how == "offline":
        report(args.model, cost=0, tokens=(0, 0), text="Not signed in", is_error=True,
               terminal_reason="api_error")
        return 1

    tokens = rng.randint(8_000, 20_000), rng.randint(400, 1_500)
    price = 4e-6 if args.model == "fake-large" else 1e-6
    cost = tokens[0] * price + tokens[1] * price * 5
    if how == "hang-hard":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    elif hasattr(signal, "SIGBREAK"):  # how Windows asks a process group to stop
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    file, answers = ANSWERS[task]
    answer = rng.choices(answers, CHANCES[args.model][guided])[0]
    call = f"toolu_{rng.getrandbits(64):016x}"
    usage = {"input_tokens": tokens[0], "output_tokens": tokens[1]}
    try:
        time.sleep(rng.uniform(0.01, 0.05))
        emit({"type": "assistant", "message": {
            "id": "msg_1", "model": args.model, "usage": usage, "content": [
                {"type": "text", "text": f"I will write {file}."},
                {"type": "tool_use", "id": call, "name": "Write",
                 "input": {"file_path": file, "content": answer}}]}})
        if how.startswith("hang"):
            for _ in range(6000):  # Windows does not cut a long sleep short for a signal
                time.sleep(0.1)
        if how == "crash":
            print("the agent crashed", file=sys.stderr)
            return 3
        Path(file).write_text(answer, encoding="utf-8")
        module, call_it, expected = TESTS[task]
        Path(f"test_{module}.py").write_text(
            f"import unittest\n\nimport {module}\n\n\nclass Example(unittest.TestCase):\n"
            f"    def test_example(self):\n        self.assertEqual({call_it}, {expected})\n",
            encoding="utf-8")
        emit({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call, "content": f"Wrote {file}"}]}})
        if cost > args.max_usd:
            report(args.model, cost=cost, tokens=tokens, is_error=True, subtype="error_max_budget_usd",
                   terminal_reason="budget_exhausted", errors=["Reached maximum budget"])
            return 1
        emit({"type": "assistant", "message": {
            "id": "msg_2", "model": args.model, "usage": {}, "content": [
                {"type": "text", "text": "Done."}]}})
    except KeyboardInterrupt:
        report(args.model, cost=cost, tokens=tokens, is_error=True, subtype="error_during_execution",
               terminal_reason="aborted_tools")
        return 1
    report(args.model, cost=cost, tokens=tokens, text="Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
