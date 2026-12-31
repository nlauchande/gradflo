"""The nursery template: the example agent's policy and the stages of growing a prompt.

No test here calls a model. The stages run against a pretend model whose
replies depend on what the prompt says, so that keeping and dropping can be
checked exactly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys

import mlflow
import pytest

from gradflo import local, scaffold

TEMPLATE = scaffold.TEMPLATE_FILES / "nursery"


@pytest.fixture(scope="module")
def modules():
    sys.path.insert(0, str(TEMPLATE))
    try:
        import desk
        import nursery
        yield desk, nursery
    finally:
        sys.path.remove(str(TEMPLATE))
        for name in ("desk", "nursery"):
            sys.modules.pop(name, None)


@pytest.fixture
def desk(modules):
    return modules[0]


@pytest.fixture
def nursery(modules):
    return modules[1]


def line(**fields):
    return {"category": "standard", "item": "tent", "unit_price": 100.0, "units": 1,
            "returned": 1, "days": 10, "fault": "", "opened": False, "wants": "refund",
            **fields}


def order(*lines, **fields):
    return {"plus": False, "prior_returns": 0, "discount": 0, "shipping": 10.0,
            "lines": list(lines), **fields}


# ------------------------------------------------------------- the policy ---


@pytest.mark.parametrize("the_order, refund, replace, escalate", [
    # change of mind: sealed, opened, and the last day of each window
    (order(line(), line(returned=0)), 100.0, [], False),
    (order(line(opened=True), line(returned=0)), 85.0, [], False),
    (order(line(days=30), line(returned=0)), 100.0, [], False),
    (order(line(days=31), line(returned=0)), 0.0, [], False),
    (order(line(days=45), line(returned=0), plus=True), 100.0, [], False),
    (order(line(days=46), line(returned=0), plus=True), 0.0, [], False),
    # what cannot be returned for a change of mind can still be faulty
    (order(line(category="clearance"), line(returned=0)), 0.0, [], False),
    (order(line(category="clearance", fault="defective", days=80), line(returned=0)),
     100.0, [], False),
    (order(line(category="made-to-order", fault="defective"), line(returned=0)), 0.0, [1], False),
    (order(line(category="perishable", fault="transit", days=3), line(returned=0)),
     100.0, [], False),
    (order(line(category="perishable", fault="transit", days=4), line(returned=0)),
     0.0, [], False),
    (order(line(fault="defective", days=90), line(returned=0)), 100.0, [], False),
    (order(line(fault="defective", days=91), line(returned=0)), 0.0, [], False),
    (order(line(fault="transit", wants="replacement"), line()), 100.0, [1], False),
    # shipping comes back only when every unit of every line is refunded as faulty
    (order(line(fault="defective", units=2, returned=2)), 210.0, [], False),
    (order(line(fault="defective", units=2, returned=1)), 100.0, [], False),
    (order(line(fault="defective"), line()), 200.0, [], False),
    # a discount, and rounding each line to the cent
    (order(line(unit_price=33.33, units=3, returned=3, opened=True), line(returned=0),
           discount=12.5), 74.37, [], False),
    # escalation: too much money, or a frequent returner with a change of mind line
    (order(line(unit_price=1000.0, units=3, returned=3), line(returned=0)), 0.0, [], True),
    (order(line(), line(returned=0), prior_returns=3), 0.0, [], True),
    (order(line(fault="defective"), line(returned=0), prior_returns=3), 100.0, [], False),
    (order(line(days=31), line(returned=0), prior_returns=5), 0.0, [], False),
])
def test_the_policy_as_code(desk, the_order, refund, replace, escalate):
    assert desk.decide(the_order) == {"refund": refund, "replace": replace,
                                      "escalate": escalate}


def test_the_limit_is_the_one_in_the_policy_text(desk):
    assert f"more than {desk.LIMIT:.2f}" in desk.POLICY
    under = order(line(unit_price=float(desk.LIMIT)), line(returned=0))
    over = order(line(unit_price=desk.LIMIT + 0.01), line(returned=0))
    assert not desk.decide(under)["escalate"]
    assert desk.decide(over)["escalate"]


def test_grading(desk):
    case = {"expected": {"refund": 120.5, "replace": [2], "escalate": False}}
    right = 'Line 1 is fine. {"refund": 120.50, "replace": [2], "escalate": false}'
    assert desk.grade(case, right)["right"]
    assert desk.grade(case, 'First {"refund": 1, "replace": []} then ' + right)["right"]
    assert not desk.grade(case, '{"refund": 120.6, "replace": [2], "escalate": false}')["right"]
    assert not desk.grade(case, '{"refund": 120.5, "replace": [], "escalate": false}')["right"]
    assert not desk.grade(case, '{"refund": 120.5, "replace": [2], "escalate": true}')["right"]
    assert desk.grade(case, "I am not sure.") == {"right": False, "readable": False,
                                                  "answer": None}
    assert not desk.grade(case, '{"refund": "lots"}')["readable"]

    escalated = {"expected": {"refund": 0.0, "replace": [], "escalate": True}}
    assert desk.grade(escalated, '{"refund": 55, "replace": [1], "escalate": true}')["right"]
    assert not desk.grade(escalated, '{"refund": 0, "replace": [], "escalate": false}')["right"]


def test_the_bundled_cases_are_the_ones_the_generator_makes(desk):
    train = desk.read_cases(TEMPLATE / "cases" / "train.jsonl")
    assert train == desk.make_cases(len(train), 1000, "t")
    unseen = desk.read_cases(TEMPLATE / "cases" / "unseen.jsonl")
    assert len(train) >= 30 and len(unseen) >= 20
    assert not {case["input"] for case in train} & {case["input"] for case in unseen}


def test_a_program_with_no_judgement_fails_the_bundled_cases(desk):
    cases = desk.read_cases(TEMPLATE / "cases" / "train.jsonl")
    assert sum(desk.grade(case, desk.stub(case))["right"] for case in cases) <= len(cases) / 10
    answers = [case["expected"] for case in cases]
    assert 0 < sum(answer["escalate"] for answer in answers) < len(cases) / 2
    assert sum(bool(answer["replace"]) for answer in answers) > len(cases) / 5


def test_fresh_unseen_cases_never_repeat(desk, tmp_path):
    desk.fresh_unseen(tmp_path, 5)
    first = desk.read_cases(tmp_path / "unseen.jsonl")
    desk.fresh_unseen(tmp_path, 5)
    second = desk.read_cases(tmp_path / "unseen.jsonl")
    assert len(first) == len(second) == 5
    assert not {case["id"] for case in first} & {case["id"] for case in second}
    assert not {case["input"] for case in first} & {case["input"] for case in second}


# -------------------------------------------------------------- the stages ---


def test_sure_better(nursery):
    cases = [f"c{n}" for n in range(30)]
    same = {case: 1.0 for case in cases}
    assert nursery.sure_better(same, same) == 0.5
    better = {case: 1.0 if n < 24 else 0.0 for n, case in enumerate(cases)}
    worse = {case: 1.0 if n < 10 else 0.0 for n, case in enumerate(cases)}
    assert nursery.sure_better(better, worse) > 0.99
    assert nursery.sure_better(worse, better) < 0.01
    one_more = {case: 1.0 if n < 11 else 0.0 for n, case in enumerate(cases)}
    assert 0.5 < nursery.sure_better(one_more, worse) < 0.9


@pytest.fixture
def garden(nursery, desk, tmp_path, monkeypatch):
    """A project folder with its own git repository and a pretend model.

    The pretend agent gets a case right when its number is below the highest
    "SKILL n" its prompt mentions (the seed has none, so it gets the first 4).
    The pretend stronger model gets everything right.
    """
    for key, value in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("nursery-test")
    root = tmp_path / "project"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "v0.md").write_text("Deal with the request.\n")
    desk.write_cases(root / "cases" / "train.jsonl", desk.make_cases(20, 1, "t"))
    desk.write_cases(root / "cases" / "unseen.jsonl", desk.make_cases(20, 2, "u"))
    if shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)

    def ask(self, model, prompt, case):
        number = int(re.findall(r"\d+", case["id"])[-1])
        skills = [int(n) for n in re.findall(r"SKILL (\d+)", prompt)] or [4]
        right = model == "strong" or (model == "agent" and number <= max(skills))
        reply = json.dumps(case["expected"]) if right else desk.stub(case)
        return {"reply": reply, "tokens": 10, "seconds": 0.1, "cost": 0.0}

    monkeypatch.setattr(nursery.Garden, "ask", ask)
    monkeypatch.setattr(nursery, "AGENT", "agent")
    monkeypatch.setattr(nursery, "STRONGER", "strong")
    monkeypatch.setattr(nursery, "GARDENER", "gardener")
    yield nursery.Garden(root)
    mlflow.set_tracking_uri(before)  # other tests share this process


def gardener(*skills):
    """A pretend gardener: one variant per skill level given."""
    def variants(garden, parent, shown, failed, of, tried, count):
        return [(f"skill {skill}", f"Deal with the request. SKILL {skill}") for skill in skills]
    return variants


def commits(garden):
    if not shutil.which("git"):
        pytest.skip("needs git")
    return subprocess.run(["git", "log", "--format=%s", "--reverse"], cwd=garden.root,
                          capture_output=True, text=True, check=True).stdout.splitlines()


def test_growing_refuses_to_start_before_the_evals_are_checked(nursery, garden):
    with pytest.raises(nursery.NurseryError, match="Check the evals first"):
        garden.grow(rounds=1, generations=1, count=2, unseen=0)


def test_the_evals_check_passes_when_the_three_come_out_in_order(garden):
    assert garden.evals() is True
    assert garden.tree["evals"] == {
        "passed": True, "stub": [0, 20], "agent": [4, 20], "stronger": [20, 20],
        "models": {"agent": "agent", "stronger": "strong"}}


def test_the_evals_check_fails_when_the_agent_is_already_as_good(nursery, garden, monkeypatch):
    monkeypatch.setattr(garden, "agent", "strong")
    assert garden.evals() is False
    assert "already gets nearly every case right" in garden.tree["log"][-1]["what"]
    with pytest.raises(nursery.NurseryError, match="Check the evals first"):
        garden.grow(rounds=1, generations=1, count=2, unseen=0)


def test_prune_keeps_a_clear_winner_and_says_why_the_rest_were_dropped(
        nursery, garden, monkeypatch):
    garden.seed()
    monkeypatch.setattr(nursery, "variants", gardener(2, 5, 10, 14))
    assert garden.sprout(4) == ["v1", "v2", "v3", "v4"]
    assert garden.prompt("v4") == "Deal with the request. SKILL 14"

    assert garden.prune() == "v4"

    prompts = garden.tree["prompts"]
    assert [prompts[name]["status"] for name in ("v1", "v2", "v3", "v4")] == [
        "dropped", "dropped", "dropped", "kept"]
    assert prompts["v1"]["why"] == "no better than v0: 2 against v0's 4 of 20"
    assert prompts["v2"]["why"] == "v4 did better: 5 against 14"
    assert prompts["v0"]["train"] == [4, 20]
    assert prompts["v4"]["why"] == "clearly better than v0: 14 against v0's 4 of 20"
    assert prompts["v4"]["train"] == [14, 20] and prompts["v4"]["parent"] == "v0"
    assert garden.tree["leader"] == "v4"
    assert commits(garden) == ["Seed: v0", "Sprout: v1, v2, v3, v4 from v0", "Prune: keep v4"]


def test_prune_drops_a_lead_that_could_be_luck(nursery, garden, monkeypatch):
    garden.seed()
    monkeypatch.setattr(nursery, "variants", gardener(5))
    garden.sprout(1)
    assert garden.prune() == "v0"
    assert garden.tree["prompts"]["v1"]["status"] == "dropped"
    assert garden.tree["prompts"]["v1"]["why"] == (
        "ahead of v0, but it could be luck: 5 against v0's 4 of 20")


def test_harden_moves_failures_into_training_and_proves_the_winner(
        nursery, desk, garden, monkeypatch):
    garden.seed()
    monkeypatch.setattr(nursery, "variants", gardener(14))
    garden.sprout(1)
    garden.prune()

    garden.harden()

    prompts = garden.tree["prompts"]
    assert prompts["v1"]["status"] == "hardened"
    assert prompts["v1"]["unseen"] == [[14, 20]] and prompts["v0"]["unseen"] == [[4, 20]]
    train = garden.read("train")
    assert len(train) == 26 and [case["id"] for case in train[20:]] == [
        f"u{n:03d}-again" for n in range(15, 21)]
    assert train[-1]["came_from"] == "v1 failed it when unseen"
    assert len(garden.read("spent")) == 14 and garden.read("unseen") == []
    assert commits(garden)[-1] == "Harden: v1, 6 failures become training cases"

    with pytest.raises(nursery.NurseryError, match="unseen.jsonl is empty"):
        garden.harden()

    # With the failures added, the next prune scores parent and child on 26 cases, and
    # asks the parent again about the cases it failed rather than reusing those replies.
    monkeypatch.setattr(nursery, "variants", gardener(20))
    calls = []
    real = nursery.Garden.ask
    monkeypatch.setattr(nursery.Garden, "ask", lambda self, model, prompt, case: (
        calls.append((prompt[-8:], case["id"])), real(self, model, prompt, case))[1])
    garden.sprout(1)
    assert garden.prune() == "v2"
    assert prompts["v2"]["why"] == "clearly better than v1: 26 against v1's 14 of 26"
    assert prompts["v1"]["train"] == [14, 20]  # as it stood when it was pruned
    assert sorted(case for prompt, case in calls if prompt == "SKILL 14") == [
        f"u{n:03d}-again" for n in range(15, 21)]


def test_a_training_winner_that_fails_unseen_cases_is_dropped(nursery, garden, monkeypatch):
    garden.seed()
    monkeypatch.setattr(nursery, "variants", gardener(14))
    garden.sprout(1)
    garden.prune()
    real = nursery.Garden.ask

    def overfit(self, model, prompt, case):  # v1 is no better than the seed off its own cases
        if case["id"].startswith("u"):
            prompt = "Deal with the request."
        return real(self, model, prompt, case)

    monkeypatch.setattr(nursery.Garden, "ask", overfit)
    garden.harden()

    assert garden.tree["leader"] == "v0"
    assert garden.tree["prompts"]["v1"]["status"] == "dropped"
    assert garden.tree["prompts"]["v1"]["why"] == (
        "won in training but did not hold up: 4 against v0's 4 of 20 unseen cases")


def test_grow_stops_before_graduating_and_graduating_is_a_separate_step(
        nursery, desk, garden, monkeypatch):
    garden.evals()
    monkeypatch.setattr(nursery, "variants", gardener(14))
    garden.grow(rounds=2, generations=1, count=1, unseen=10)

    assert garden.tree["leader"] == "v1"
    assert "graduated" not in garden.tree
    assert not (garden.prompts / "graduated.md").exists()
    assert "ready for your sign-off" in garden.tree["log"][-1]["what"]
    assert len(garden.tree["prompts"]["v1"]["unseen"]) == 2  # hardened twice, on fresh cases

    garden.graduate()
    assert garden.tree["graduated"] == "v1"
    assert (garden.prompts / "graduated.md").read_text() == "Deal with the request. SKILL 14\n"
    assert commits(garden)[-1] == "Graduate: v1"

    again = nursery.Garden(garden.root)  # everything needed is in the folder
    assert again.tree == garden.tree
    text = "\n".join(nursery.tree_lines(again.tree))
    assert "v1  graduated" in text and "v0  kept" in text
    assert "<b>v1</b>" in nursery.tree_html(again.tree)


def test_every_attempt_is_an_mlflow_run_and_no_case_is_asked_twice(nursery, garden, monkeypatch):
    garden.seed()
    monkeypatch.setattr(nursery, "variants", gardener(14, 2))
    garden.sprout(2)
    garden.prune()
    runs = mlflow.search_runs(experiment_names=["nursery-test"], order_by=["start_time"])
    assert list(runs["params.prompt"]) == ["v0", "v0", "v1", "v2"]
    assert list(runs["params.stage"]) == ["seed", "prune", "prune", "prune"]
    assert list(runs["metrics.right"]) == [4, 4, 14, 2]
    assert list(runs["metrics.new_model_calls"]) == [20, 0, 20, 20]
    assert set(runs["tags.nursery.parent"]) == {"", "v0"}


def test_a_run_stops_when_the_model_keeps_failing(nursery, garden, monkeypatch):
    monkeypatch.setattr(nursery.Garden, "ask", lambda self, model, prompt, case: {
        "reply": "", "tokens": 0, "seconds": 0.0, "cost": 0.0, "error": "usage limit reached"})
    with pytest.raises(nursery.NurseryError, match="20 of 20 calls .* usage limit reached"):
        garden.seed()
    assert not garden.cache_file.exists()


@pytest.mark.skipif(local.WINDOWS, reason="uses a shell script as a stand-in for claude")
def test_a_model_is_called_through_claude_code(nursery, tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "prompt = open(args[args.index('--system-prompt-file') + 1]).read()\n"
        "print(json.dumps({'is_error': False, 'total_cost_usd': 0.01,\n"
        "                  'usage': {'output_tokens': 7},\n"
        "                  'result': json.dumps({'args': args, 'prompt': prompt,\n"
        "                                        'given': sys.stdin.read()})}))\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

    answer = nursery.claude("small-model/no-thinking", "Be careful.", "An order.")

    seen = json.loads(answer["reply"])
    assert seen["prompt"] == "Be careful." and seen["given"] == "An order."
    args = seen["args"]
    assert args[args.index("--model") + 1] == "small-model"
    assert args[args.index("--tools") + 1] == ""  # the agent gets no tools
    assert args[args.index("--settings") + 1] == '{"alwaysThinkingEnabled": false}'
    assert answer["tokens"] == 7 and answer["cost"] == 0.01 and "error" not in answer
    assert "--settings" not in json.loads(nursery.claude("m", "p", "t")["reply"])["args"]

    fake.write_text("#!/bin/sh\necho '{\"is_error\": true, \"result\": \"usage limit reached\"}'\n")
    monkeypatch.setattr(nursery.time, "sleep", lambda seconds: None)
    assert nursery.claude("m", "p", "t")["error"] == "usage limit reached"


def test_without_claude_code_a_real_run_says_what_it_needs(nursery, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(nursery.NurseryError, match="practice run"):
        nursery.claude("m", "p", "t")
