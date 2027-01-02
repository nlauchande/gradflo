"""The agent-experiments template: can its answers be trusted?

Everything here uses the fake agent or a few lines of Python in its place, and
a throwaway MLflow store.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time

import mlflow
import numpy as np
import pandas as pd
import pytest

from gradflo import scaffold

TEMPLATE = scaffold.TEMPLATE_FILES / "agent-experiments"
sys.path.insert(0, str(TEMPLATE))  # import the template's modules as its own scripts do
try:
    import agents
    import compare
    import experiment
    import harnesses
finally:
    sys.path.remove(str(TEMPLATE))


@pytest.fixture(scope="module")
def empty_store(tmp_path_factory):
    """An MLflow database with its tables. Making them takes seconds, copying does not."""
    file = tmp_path_factory.mktemp("store") / "empty.db"
    mlflow.MlflowClient(f"sqlite:///{file.as_posix()}").search_experiments()
    return file


@pytest.fixture
def store(tmp_path, monkeypatch, empty_store):
    """An empty MLflow store, and nothing in the environment that changes a run."""
    for name in ("GRADFLO_QUICK", "MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(name, raising=False)

    def new(name="mlflow"):
        file = shutil.copy(empty_store, tmp_path / f"{name}.db")
        uri = f"sqlite:///{file.as_posix()}"
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
        mlflow.set_tracking_uri(uri)
        monkeypatch.chdir(tmp_path)  # where a store like this keeps its files
        return uri

    # MLflow remembers the experiment in both of these, and other tests share this process.
    monkeypatch.setattr("mlflow.tracking.fluent._active_experiment_id", None)
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    new()
    yield new
    mlflow.set_tracking_uri(None)
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)


ARMS = '[[arms]]\nname = "a"\n[[arms]]\nname = "b"\n'


def project(folder, *, repeats=1, cap=10.0, agent="", arms=ARMS, tasks=("median",), top="",
            name="t"):
    """A copy of the template with its own experiment.toml. Returns that file."""
    shutil.copytree(TEMPLATE, folder, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "results"))
    if "harness" not in agent:
        agent = f'harness = "fake"\n{agent}'
    text = f'name = "{name}"\nrepeats = {repeats}\ncap_usd = {cap}\n{top}\n[agent]\n{agent}\n{arms}\n'
    text += "".join(f'[[tasks]]\nname = "{task}"\n' for task in tasks)
    (folder / "experiment.toml").write_text(text, encoding="utf-8")
    return folder / "experiment.toml"


def go(config, **kwargs):
    return experiment.run(config, log=lambda text: None, **kwargs)


def rows(config, name="t"):
    file = config.parent / "results" / name / "runs.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def finished(config, name="t"):
    return [r for r in rows(config, name) if r["event"] == "finished"]


def in_mlflow(name="t"):
    return mlflow.search_runs(experiment_names=[f"gradflo-agents-{name}"],
                              filter_string="tags.`gradflo.role` = 'run'")


def agent_script(config, code):
    """Use a few lines of Python as the agent. It finds its workspace in the
    current folder and the prompt on standard input."""
    script = config.parent / "my_agent.py"
    script.write_text("import json, os, pathlib, sys\nprompt = sys.stdin.read()\n" + code,
                      encoding="utf-8")
    command = json.dumps([sys.executable, str(script)])
    config.write_text(config.read_text(encoding="utf-8").replace(
        'harness = "fake"', f'harness = "command"\ncommand = {command}'), encoding="utf-8")
    return script


# ---------------------------------------------------- the statistics ---

SCORES = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0])
# How often each score comes up, for a hard, an easy and a middling task.
TASKS = [np.array(p) / sum(p) for p in ([5, 2, 1, 1, 1, 1], [1, 1, 1, 2, 3, 6], [1, 2, 3, 3, 2, 1])]


def simulate(seed, repeats, lifts):
    """A made-up experiment. An arm with a lift of 0.4 turns 40% of its runs into full scores."""
    rng = np.random.default_rng(seed)
    data = []
    for arm, lift in enumerate(lifts):
        for task, chances in enumerate(TASKS):
            chances = chances * (1 - lift) + lift * np.eye(6)[5]
            data += [(f"arm{arm}", f"task{task}", s) for s in rng.choice(SCORES, repeats, p=chances)]
    return pd.DataFrame(data, columns=["arm", "task", "score"])


def share_with(verdict, repeats, lifts, experiments=300, **kwargs):
    return np.mean([
        any(c.verdict == verdict for c in compare.compare(
            simulate(seed, repeats, lifts), shuffles=500, seed=seed, **kwargs))
        for seed in range(experiments)])


def test_identical_arms_rarely_look_different():
    # 5% is allowed; 300 experiments cannot tell 5% from 8.5%.
    assert share_with(compare.CLEAR, 7, [0, 0]) < 0.085
    assert share_with(compare.CLEAR, 7, [0, 0, 0]) < 0.085  # any of three pairs


def test_a_planted_difference_is_found():
    assert share_with(compare.CLEAR, 20, [0, 0.6]) > 0.95
    found = compare.compare(simulate(1, 20, [0, 0.6]))[0]
    assert found.difference > 0 and found.low < found.difference < found.high
    assert found.spread == pytest.approx(0.3, abs=0.1)


def test_too_few_runs_is_said_as_such():
    runs = pd.DataFrame([("a", "t", 0.0), ("b", "t", 1.0)], columns=["arm", "task", "score"])
    assert compare.compare(runs)[0].verdict == compare.TOO_FEW


def test_equally_good_needs_evidence():
    # A real gap as large as `close_enough` must not pass as equally good.
    gap = np.mean([1 - p @ SCORES for p in TASKS])
    assert share_with(compare.CLOSE, 30, [0, 0.1 / gap], close_enough=0.1) < 0.06
    # Two perfect arms with two runs each are not proof either; with many they are.
    def perfect(n):
        data = [(a, t, 1.0) for a in "ab" for t in "xyz" for _ in range(n)]
        return compare.compare(pd.DataFrame(data, columns=["arm", "task", "score"]),
                               close_enough=0.1)[0].verdict
    assert perfect(2) == compare.UNCLEAR
    assert perfect(40) == compare.CLOSE


def test_every_task_counts_the_same():
    runs = pd.DataFrame([("a", "x", 0), ("b", "x", 1)] * 2 + [("a", "y", 0), ("b", "y", 0)] * 50,
                        columns=["arm", "task", "score"])
    assert compare.compare(runs)[0].difference == pytest.approx(0.5)


def test_cost_per_pass_includes_the_runs_that_fail():
    runs = pd.DataFrame({"arm": "a", "task": ["x"] * 4, "passed": [True, False, False, False],
                         "cost_counted_usd": [0.1, 0.1, 0.2, 0.2]})
    result = compare.cost_per_pass(runs, "a")
    assert result["usd_per_pass"] == pytest.approx(0.6)
    assert result["high"] is None  # some draws have no pass at all
    assert compare.cost_per_pass(runs.assign(passed=False), "a")["usd_per_pass"] is None


# ------------------------------------------------- reading an agent's output ---

CLAUDE_CODE = harnesses.HARNESSES["claude-code"]
SAID = {"type": "assistant", "message": {"id": "1", "model": "m", "content": [],
                                         "usage": {"input_tokens": 5, "output_tokens": 2}}}


@pytest.mark.parametrize("events, code, state, cost", [
    ([SAID, {"type": "result", "is_error": False, "total_cost_usd": 0.2}], 0, "completed", 0.2),
    ([SAID, {"type": "result", "is_error": True, "subtype": "error_max_budget_usd",
             "total_cost_usd": 0.5}], 1, "over_budget", 0.5),
    ([SAID], 137, "failed", None),  # killed: nobody knows what it cost
    ([], 1, "unavailable", 0),  # never got as far as a model
    # Not signed in, as Claude Code 2.1 reports it.
    ([{"type": "assistant", "message": {"id": "2", "model": "<synthetic>", "content": []}},
      {"type": "result", "is_error": True, "terminal_reason": "api_error", "api_error_status": None,
       "total_cost_usd": 0, "result": "Not logged in"}], 1, "unavailable", 0),
    # An outage half-way is not the arm's fault, but the money is gone.
    ([SAID, {"type": "result", "is_error": True, "terminal_reason": "api_error",
             "api_error_status": 529, "total_cost_usd": 0.1}], 1, "unavailable", 0.1),
    ([SAID, {"type": "result", "is_error": True, "terminal_reason": "api_error",
             "api_error_status": 400, "total_cost_usd": 0.1}], 1, "failed", 0.1),
])
def test_how_a_run_ended(events, code, state, cost):
    outcome = CLAUDE_CODE.read_outcome(events, code)
    assert (outcome.state, outcome.cost_usd) == (state, cost)


def test_tokens_include_the_cache_and_subagents():
    result = {"type": "result", "is_error": False, "modelUsage": {
        "big": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100,
                "cacheCreationInputTokens": 20},
        "small": {"inputTokens": 1, "outputTokens": 1}}}
    outcome = CLAUDE_CODE.read_outcome([SAID, result], 0)
    assert outcome.tokens == {"input": 131, "cached": 100, "output": 6, "total": 137}
    assert outcome.model == "big, small"


def test_the_agent_gets_a_clean_environment(monkeypatch):
    for name in ("MLFLOW_TRACKING_URI", "CLAUDE_CODE_SESSION_ID", "GRADFLO_QUICK", "VIRTUAL_ENV",
                 "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(name, "x")
    env = agents.clean_env()
    assert not {"MLFLOW_TRACKING_URI", "CLAUDE_CODE_SESSION_ID", "GRADFLO_QUICK", "VIRTUAL_ENV"} & set(env)
    assert {"CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"} <= set(env)  # how it signs in


# ------------------------------------------------------------ the settings ---


@pytest.mark.parametrize("change, message", [
    (("repeats = 1", "repeats = 1\nrepeat = 2"), "unknown setting: repeat"),
    (("repeats = 1", "repeats = 0"), "`repeats` must be more than 0"),
    (('harness = "fake"', 'harness = "claude-code"'), "needs a `model`"),
    (('harness = "fake"', 'harness = "codex"'), "It can be claude-code, fake, command"),
    (('harness = "fake"', 'harness = "claude-code"\nmodel = "sonnet"'), "`sonnet` is a short name"),
    (('harness = "fake"', 'harness = "fake"\nversion = 2.1'), "`version` must be in quotes"),
    (('name = "b"', 'name = "b"\nharness = "command"'), "Arm b needs a `command`"),
    (('name = "b"', 'name = "a"'), "Two arms have the same name"),
    (('name = "b"', 'name = "b/c"'), "letters, digits"),
    (('name = "b"', 'name = "b"\nmax_attempts = 2'), "no `gate`"),
    (('name = "b"', 'name = "b"\nfiles = "nowhere"'), "there is no folder"),
    (('name = "b"', 'name = "b"\nremove = ["../x"]'), "outside the workspace"),
    (('name = "median"', 'name = "nothing"'), "there is no file"),
])
def test_mistakes_in_the_settings_are_explained(change, message, tmp_path):
    config = project(tmp_path / "p")
    text = config.read_text(encoding="utf-8")
    assert change[0] in text
    config.write_text(text.replace(*change), encoding="utf-8")
    with pytest.raises(experiment.ExperimentError, match=message):
        experiment.load(config)


def test_the_bundled_example_is_valid_and_costs_nothing_to_plan(store, tmp_path):
    config = project(tmp_path / "p")
    shutil.copy(TEMPLATE / "experiment.toml", config)
    plan = go(config, dry_run=True)
    assert plan["state"] == "planned" and plan["done"] == 0
    assert plan["most_usd"] == pytest.approx(plan["planned"] * 0.10)
    assert not (config.parent / "results").exists()


def test_the_order_is_mixed_and_starts_with_one_task_in_every_arm(tmp_path):
    loaded = experiment.load(project(tmp_path / "p", tasks=("median", "slugify", "duration")))
    order = experiment.schedule(loaded, 6)
    assert len(order) == len(set(order)) == 2 * 3 * 6
    assert {arm for arm, *_ in order[:2]} == {"a", "b"} and len({t for _, t, _ in order[:2]}) == 1
    assert {order[i][0] for i in range(0, 36, 2)} == {"a", "b"}  # neither arm always goes first
    assert experiment.schedule(loaded, 3) == order[:18]  # more repeats only add to the end


# --------------------------------------------------------------- the runs ---


def test_bad_endings_are_recorded_and_not_dropped(store, tmp_path):
    outcomes = {"a/median/1/1": "crash", "b/median/1/1": "hang", "a/median/2/1": "offline-once"}
    args = json.dumps([part for seed, how in outcomes.items() for part in ("--outcome", f"{seed}={how}")])
    config = project(tmp_path / "p", repeats=2, agent=f"args = {args}\ntimeout_seconds = 3")

    result = go(config)

    assert result["state"] == "complete" and result["done"] == 4
    ends = {(r["arm"], r["repeat"], r["take"]): r for r in finished(config)}
    crash, hang, offline = ends["a", 1, 1], ends["b", 1, 1], ends["a", 2, 1]
    assert crash["state"] == "failed" and "the agent crashed" in crash["error"]
    assert crash["cost_usd"] is None and crash["cost_counted_usd"] == 0.5  # the most it could be
    assert hang["state"] == "timed_out" and hang["cost_usd"] > 0  # it was asked to stop, and reported
    assert crash["score"] is not None and hang["score"] is not None  # scored on what was left
    assert offline["state"] == "unavailable" and offline["score"] is None
    assert ends["a", 2, 2]["state"] == "completed"  # made again
    assert "did not say what it cost" in result["markdown"]

    runs = in_mlflow()
    assert len(runs) == 5
    assert dict(zip(runs["tags.state"], runs["status"])) == {
        "failed": "FAILED", "timed_out": "KILLED", "unavailable": "FAILED", "completed": "FINISHED"}


def test_an_agent_that_will_not_stop_is_killed(store, tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "GRACE_SECONDS", 1)
    config = project(tmp_path / "p", agent='args = ["--outcome", "a/median/1/1=hang-hard"]\n'
                                           "timeout_seconds = 2")
    started = time.monotonic()
    go(config)
    assert time.monotonic() - started < 30
    row = next(r for r in finished(config) if r["arm"] == "a")
    assert row["state"] == "timed_out" and row["cost_usd"] is None


def test_it_stops_at_the_cap_and_goes_on_when_that_is_raised(store, tmp_path):
    config = project(tmp_path / "p", repeats=4, cap=0.16, agent="max_usd_per_run = 0.1")
    first = go(config)
    assert first["state"] == "capped" and 0 < first["done"] < 8
    assert first["spent_usd"] <= 0.16 < first["spent_usd"] + 0.1
    assert go(config)["done"] == first["done"]  # still capped, nothing new
    second = go(config, cap_usd=5)
    assert second["state"] == "complete" and second["done"] == 8
    keys = [(r["arm"], r["repeat"]) for r in finished(config)]
    assert len(keys) == len(set(keys)) == 8


def test_no_model_stops_the_experiment(store, tmp_path):
    args = json.dumps(["--outcome", "a/median/1/1=offline", "--outcome", "b/median/1/1=offline"])
    config = project(tmp_path / "p", agent=f"args = {args}")
    result = go(config)
    assert result["state"] == "unavailable" and result["done"] == 0 and result["spent_usd"] == 0
    assert len(finished(config)) == 3


@pytest.mark.skipif(os.name == "nt", reason="uses SIGKILL")
def test_a_killed_experiment_continues_without_losing_or_repeating_runs(store, tmp_path):
    config = project(tmp_path / "p", repeats=3,
                     agent='args = ["--outcome", "a/median/2/1=hang-once"]\ntimeout_seconds = 60')
    process = subprocess.Popen([sys.executable, "experiment.py"], cwd=config.parent,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ledger = config.parent / "results" / "t" / "runs.jsonl"
    deadline = time.monotonic() + 60

    def hanging():
        return ledger.exists() and any(r["event"] == "started" and (r["arm"], r["repeat"]) == ("a", 2)
                                       for r in rows(config))
    while not hanging() and time.monotonic() < deadline:
        time.sleep(0.1)
    process.send_signal(signal.SIGKILL)
    process.wait()
    before = finished(config)
    with ledger.open("a", encoding="utf-8") as file:
        file.write('{"event": "finished", "arm": "b", "ta')  # a line cut off by the crash

    plan = config.parent / "results" / "t" / "plan.json"
    frozen = json.loads(plan.read_text(encoding="utf-8"))
    result = go(config)

    assert result["state"] == "complete" and result["done"] == 6
    after = [r for r in agents.read_events(ledger) if r["event"] == "finished"]
    assert after[:len(before)] == before
    counted = [(r["arm"], r["repeat"]) for r in after if r["state"] == "completed"]
    assert sorted(counted) == [(a, n) for a in "ab" for n in (1, 2, 3)]
    lost = next(r for r in after if r["state"] == "interrupted")
    assert (lost["arm"], lost["repeat"]) == ("a", 2)
    assert result["spent_usd"] >= lost["cost_counted_usd"] == 0.5
    assert json.loads(plan.read_text(encoding="utf-8")) == frozen
    assert len(in_mlflow()) == len(after)


def test_only_one_process_runs_an_experiment(store, tmp_path):
    config = project(tmp_path / "p")
    _, record = experiment.open_experiment(config, None)
    with record.lock(), pytest.raises(experiment.ExperimentError, match="Another process"):
        go(config)
    assert go(config)["state"] == "complete"


def test_the_comparison_is_fixed_once_it_starts(store, tmp_path):
    config = project(tmp_path / "p")
    go(config, max_runs=1)
    scorer = config.parent / "tasks" / "median" / "score.py"
    original = scorer.read_text(encoding="utf-8")
    scorer.write_text(original + "\n# easier\n", encoding="utf-8")
    with pytest.raises(experiment.ExperimentError, match="tasks.median.score changed"):
        go(config)
    scorer.write_text(original, encoding="utf-8")
    text = config.read_text(encoding="utf-8").replace("repeats = 1", "repeats = 2")
    config.write_text(text, encoding="utf-8")
    result = go(config)  # more repeats are fine, and the report says so
    assert result["done"] == 4 and "repeats was raised after the start" in result["markdown"]


def test_an_empty_mlflow_is_filled_from_the_record(store, tmp_path):
    config = project(tmp_path / "p", repeats=2)
    go(config)
    before = in_mlflow().sort_values("params.arm")["metrics.score"].tolist()
    store("another")
    result = experiment.report(config, evaluation_runs=True)
    assert in_mlflow().sort_values("params.arm")["metrics.score"].tolist() == before
    experiment.report(config)
    assert len(in_mlflow()) == 4  # not copied twice

    traces = mlflow.search_traces(
        locations=[mlflow.get_experiment_by_name("gradflo-agents-t").experiment_id], return_type="list")
    assert len(traces) == 4
    scores = {a.name: a.value for a in traces[0].info.assessments}
    assert 0 <= scores["score"] <= 1
    names = [span.name for span in traces[0].data.spans]
    assert "Write" in names and "attempt 1" in names
    said = [span for span in traces[0].data.spans if span.span_type == "LLM"]
    assert "stats.py" in str(said[0].inputs) and "Wrote stats.py" in str(said[1].inputs)
    # The repeats are told apart, so MLflow's own comparison can pair them.
    evaluated = result["mlflow"]["evaluation_runs"]
    paired = mlflow.genai.compare_evaluations(evaluated["b"], evaluated["a"])
    assert len(paired.paired_rows) == 2 and not paired.unpaired_baseline_trace_ids


# ------------------------------------------------------- workspaces and arms ---


def test_the_hidden_tests_and_the_arms_name_stay_hidden(store, tmp_path):
    config = project(tmp_path / "p", arms='[[arms]]\nname = "secret-arm"\n')
    agent_script(config, """
seen = [str(p) for p in pathlib.Path.cwd().parent.rglob("*") if ".git" not in p.parts]
print(json.dumps({"seen": seen, "prompt": prompt, "env": dict(os.environ), "cwd": os.getcwd()}))
""")
    result = go(config)
    folder = config.parent / "results" / "t" / "runs" / "secret-arm.median.1.1" / "attempt-1"
    seen = json.loads((folder / "transcript.jsonl").read_text(encoding="utf-8"))
    assert [os.path.basename(p) for p in seen["seen"]] == ["project", "stats.py"]
    assert "secret-arm" not in json.dumps(seen) and "score.py" not in json.dumps(seen)
    assert str(config.parent) not in seen["cwd"]
    assert not any(name.startswith("MLFLOW") for name in seen["env"])
    assert result["state"] == "complete" and not result["warnings"][1:]


def test_reading_the_project_folder_is_reported(store, tmp_path):
    config = project(tmp_path / "p", arms='[[arms]]\nname = "a"\n')
    agent_script(config, f"print(json.dumps({{'looked at': {str(config.parent)!r}}}))\n")
    assert "Read the transcripts of: a/median/1" in go(config)["markdown"]


def git(folder, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
         *args], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


def test_arms_from_commits_of_a_repository(store, tmp_path):
    guidance = tmp_path / "guidance"
    guidance.mkdir()
    git(guidance, "init", "-b", "main")
    for text in ("one", "two"):
        (guidance / "CLAUDE.md").write_text(text)
        (guidance / "other.txt").write_text("not wanted")
        git(guidance, "add", "-A")
        git(guidance, "commit", "-m", text)
    git(guidance, "tag", "v2")
    start = 'repo = "../guidance"\npaths = ["CLAUDE.md"]\n'
    config = project(tmp_path / "p", repeats=2, arms=(
        f'[[arms]]\nname = "old"\n{start}ref = "v2^"\n[[arms]]\nname = "new"\n{start}ref = "main"\n'
        '[[arms]]\nname = "none"\nremove = ["stats.py"]\n'))
    agent_script(config, """
files = sorted(p.name for p in pathlib.Path.cwd().iterdir() if p.name != ".git")
print(json.dumps({"files": files, "text": pathlib.Path("CLAUDE.md").read_text() if "CLAUDE.md" in files else ""}))
""")
    go(config, max_runs=3)
    tip = git(guidance, "rev-parse", "main")
    (guidance / "CLAUDE.md").write_text("three")
    git(guidance, "commit", "-am", "three")  # the branch moves on during the experiment
    go(config)

    def saw(arm, repeat):
        file = config.parent / "results/t/runs" / f"{arm}.median.{repeat}.1/attempt-1/transcript.jsonl"
        return json.loads(file.read_text(encoding="utf-8"))
    for repeat in (1, 2):
        assert saw("old", repeat) == {"files": ["CLAUDE.md", "stats.py"], "text": "one"}
        assert saw("new", repeat)["text"] == "two"
        assert saw("none", repeat)["files"] == []
    assert set(in_mlflow().query("`tags.arm` == 'new'")["params.arm_version"]) == {tip}


GATED = ('[[arms]]\nname = "a"\ngate = "gate.py"\nmax_attempts = 3\n'
         '[[arms]]\nname = "b"\nmodel = "fake-large"\nmax_usd_per_run = 0.2\n')


def test_a_gate_sends_work_back_and_the_attempts_share_the_money(store, tmp_path):
    config = project(tmp_path / "p", arms=GATED, agent="max_usd_per_run = 1.0")
    (config.parent / "gate.py").write_text(
        "import json, pathlib, sys\nn = len(pathlib.Path(sys.argv[1], 'tries').read_text()) "
        "if pathlib.Path(sys.argv[1], 'tries').exists() else 0\n"
        "print(json.dumps({'pass': n >= 2, 'feedback': f'only {n}', 'cost_usd': 0.05}))\n")
    agent_script(config, """
with open("tries", "a") as f: f.write("x")
print(json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.1, "prompt": prompt}))
""")
    go(config)
    a = next(r for r in finished(config) if r["arm"] == "a")
    assert a["state"] == "completed" and a["attempts"] == 2
    assert a["cost_usd"] == pytest.approx(0.3)  # two calls and two gates
    second = config.parent / "results/t/runs/a.median.1.1/attempt-2/prompt.txt"
    assert "only 1" in second.read_text(encoding="utf-8")
    assert "stats.py" in second.read_text(encoding="utf-8")  # the task is still there
    steps = mlflow.MlflowClient().get_metric_history(
        in_mlflow().query("`tags.arm` == 'a'")["run_id"].iloc[0], "attempt/gate_passed")
    assert [(m.step, m.value) for m in steps] == [(1, 0), (2, 1)]


@pytest.mark.parametrize("budget, attempts, reason", [(1.0, 3, "3 times"), (0.21, 2, "was left")])
def test_a_gate_that_never_says_yes(budget, attempts, reason, store, tmp_path):
    config = project(tmp_path / "p", arms=GATED, agent=f"max_usd_per_run = {budget}")
    (config.parent / "gate.py").write_text("print('{\"pass\": false, \"feedback\": \"no\"}')\n")
    agent_script(config, "print(json.dumps({'type': 'result', 'total_cost_usd': 0.1}))\n")
    result = go(config)
    row = next(r for r in finished(config) if r["arm"] == "a")
    assert row["state"] == "rejected" and row["attempts"] == attempts and reason in row["error"]
    assert row["score"] is not None and result["done"] == 2  # it counts


def test_a_model_and_a_limit_for_each_arm(tmp_path):
    loaded = experiment.load(_with_gate(project(tmp_path / "p", arms=GATED,
                                                agent='model = "fake-small"\nmax_usd_per_run = 0.1')))
    assert [(a.agent.model, a.agent.max_usd_per_run) for a in loaded.arms.values()] == [
        ("fake-small", 0.1), ("fake-large", 0.2)]


def test_a_harness_for_each_arm(store, tmp_path, monkeypatch):
    """A new harness is one class. An arm that uses it does not get the model
    and arguments meant for the harness in [agent]."""
    class Other(harnesses.Fake):
        def version(self, config):
            return "other-1"

        def read_outcome(self, events, returncode):  # one that never says what it cost
            outcome = super().read_outcome(events, returncode)
            outcome.cost_usd, outcome.agent_version = None, "other-1"
            return outcome

        def read_steps(self, events, start_ns, end_ns):
            return [{"kind": "tool", "name": "other tool", "parent": None, "id": "1", "input": {},
                     "output": "", "error": False, "start": start_ns, "end": end_ns}]

    monkeypatch.setitem(harnesses.HARNESSES, "other", Other())
    config = project(tmp_path / "p", agent='model = "fake-large"\nmax_usd_per_run = 0.3',
                     arms='[[arms]]\nname = "a"\n[[arms]]\nname = "b"\nharness = "other"\n')
    loaded = experiment.load(config).arms
    assert [(a.agent.harness, a.agent.model) for a in loaded.values()] == [("fake", "fake-large"), ("other", "")]

    result = go(config)

    ends = {r["arm"]: r for r in finished(config)}
    assert (ends["a"]["agent_version"], ends["b"]["agent_version"]) == ("fake-1", "other-1")
    assert ends["b"]["cost_usd"] is None and ends["b"]["cost_counted_usd"] == 0.3
    assert "run by fake and other" in result["markdown"]
    assert "**Simulated data.** The runs of a, b come" in result["markdown"]  # nobody takes it for real
    assert not any("updated during" in text for text in result["warnings"])
    assert dict(zip(in_mlflow()["params.arm"], in_mlflow()["params.harness"])) == {"a": "fake", "b": "other"}
    traces = mlflow.search_traces(
        locations=[mlflow.get_experiment_by_name("gradflo-agents-t").experiment_id], return_type="list")
    tools = {t.info.tags["arm"]: {s.name for s in t.data.spans} for t in traces}
    assert "Write" in tools["a"] and "other tool" in tools["b"]


def test_a_harness_that_is_not_installed_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(harnesses.shutil, "which", lambda name: None if name == "claude" else name)
    config = project(tmp_path / "p", agent='harness = "claude-code"\nmodel = "claude-x-1"')
    with pytest.raises(experiment.ExperimentError, match="claude is not installed"):
        go(config, dry_run=True)


# ------------------------------------------- one version and one model ---


@pytest.mark.parametrize("asked, got, same", [
    ("claude-sonnet-5-6", "claude-sonnet-5-6", True),
    ("claude-sonnet-5-6", "claude-sonnet-5-6-20261101", True),  # with its date
    ("claude-sonnet-5-6[1m]", "claude-sonnet-5-6", True),  # an option, not another model
    ("claude-sonnet-5-6", "us.anthropic.claude-sonnet-5-6-v1:0", True),  # as a cloud names it
    ("claude-sonnet-5-6", "claude-sonnet-5-5", False),
    ("claude-sonnet-5", "claude-sonnet-5-6", False),
    ("claude-sonnet-5-6", "claude-haiku-5-5", False),
])
def test_a_model_is_known_by_its_full_name(asked, got, same):
    assert harnesses.same_model(asked, got) is same


def test_the_agents_own_turns_are_told_from_its_helpers():
    def said(model, parent=None):
        return {"type": "assistant", "parent_tool_use_id": parent,
                "message": {"id": model, "model": model, "content": []}}

    events = [{"type": "system", "subtype": "init", "model": "claude-a-1", "claude_code_version": "2.0"},
              said("claude-a-1"), said("claude-small-1", parent="toolu_1"),
              {"type": "result", "is_error": False,
               "modelUsage": {"claude-a-1": {}, "claude-small-1": {}}}]
    outcome = CLAUDE_CODE.read_outcome(events, 0)
    assert (outcome.model, outcome.main_model) == ("claude-a-1, claude-small-1", "claude-a-1")
    held = harnesses.AgentConfig("claude-code", "2.0", "claude-a-1")
    assert CLAUDE_CODE.mismatch(held, outcome) == ""  # a subagent may use a smaller model
    assert "claude-a-1 did this run" in CLAUDE_CODE.mismatch(
        harnesses.AgentConfig("claude-code", "2.0", "claude-b-1"), outcome)
    assert "made by version 2.0" in CLAUDE_CODE.mismatch(
        harnesses.AgentConfig("claude-code", "2.1", "claude-a-1"), outcome)
    # A run that never reached a model still says which one it was going to use.
    assert CLAUDE_CODE.read_outcome(events[:1], 1).main_model == "claude-a-1"


def test_another_version_than_asked_for_starts_nothing(store, tmp_path, monkeypatch):
    config = project(tmp_path / "p", agent='version = "fake-2"')
    with pytest.raises(experiment.ExperimentError,
                       match="Arm a asks for fake fake-2, and this machine has fake-1"):
        go(config)
    assert not (config.parent / "results" / "t" / "plan.json").exists()

    monkeypatch.setattr(harnesses.ClaudeCode, "version", lambda self, config: "2.1.358")
    config = project(tmp_path / "q", agent='harness = "claude-code"\nmodel = "claude-x-1"\n'
                                           'version = "2.1.354"')
    with pytest.raises(experiment.ExperimentError,
                       match="npm install -g @anthropic-ai/claude-code@2.1.354"):
        go(config, dry_run=True)


def test_the_version_at_the_first_run_is_kept_to_the_last(store, tmp_path, monkeypatch):
    config = project(tmp_path / "p", repeats=2)
    assert go(config, max_runs=1)["held_to"]["a"] == {"harness": "fake", "version": "fake-1", "model": ""}

    monkeypatch.setattr(harnesses.Fake, "version", lambda self, config: "fake-2")  # an update
    with pytest.raises(experiment.ExperimentError,
                       match="so far were made with fake fake-1, and this machine has fake-2"):
        go(config)
    assert len(finished(config)) == 1  # nothing was added

    monkeypatch.undo()
    config.write_text(config.read_text(encoding="utf-8").replace(
        'harness = "fake"', 'harness = "fake"\nversion = "fake-2"'), encoding="utf-8")
    with pytest.raises(experiment.ExperimentError, match="its runs so far were made with fake-1"):
        go(config)

    config.write_text(config.read_text(encoding="utf-8").replace("fake-2", "fake-1"), encoding="utf-8")
    result = go(config)  # naming the version it already had changes nothing
    assert result["state"] == "complete" and result["done"] == 4
    assert "a to fake fake-1" in result["markdown"]
    assert {r["agent_version"] for r in finished(config)} == {"fake-1"}


def test_a_run_by_another_version_is_left_out_and_stops_the_experiment(store, tmp_path, monkeypatch):
    """The harness is updated between the check at the start and a run."""
    class Updated(harnesses.Fake):
        now = "fake-2"

        def read_outcome(self, events, returncode):
            outcome = super().read_outcome(events, returncode)
            outcome.agent_version = self.now
            return outcome

    monkeypatch.setitem(harnesses.HARNESSES, "fake", Updated())
    config = project(tmp_path / "p")

    result = go(config)

    assert result["state"] == "mismatched" and result["done"] == 0
    (row,) = finished(config)
    assert row["state"] == "mismatched" and row["score"] is None
    assert row["error"] == "this run was made by version fake-2, and the experiment is held to fake-1"
    assert result["spent_usd"] == row["cost_counted_usd"] > 0  # the money is gone all the same

    Updated.now = "fake-1"  # put right
    result = go(config)
    assert result["state"] == "complete" and result["done"] == 2
    assert [(r["take"], r["state"]) for r in finished(config) if r["started"] != row["started"]
            and (r["arm"], r["task"]) == (row["arm"], row["task"])] == [(2, "completed")]


def test_a_run_by_another_model_is_left_out(store, tmp_path):
    config = project(tmp_path / "p", arms='[[arms]]\nname = "a"\n', agent='model = "claude-a-1"')
    script = agent_script(config, """
def say(model, parent=None):
    print(json.dumps({"type": "assistant", "parent_tool_use_id": parent,
                      "message": {"id": model, "model": model, "content": []}}))
say("claude-a-1")
say("claude-small-1", "toolu_1")  # a subagent
if os.environ.get("FELL_BACK"):
    say("claude-b-1")
print(json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.01}))
""")
    os.environ["FELL_BACK"] = "1"
    try:
        result = go(config)
    finally:
        del os.environ["FELL_BACK"]
    (row,) = finished(config)
    assert result["state"] == "mismatched" and row["state"] == "mismatched"
    assert row["error"] == "claude-b-1 did this run, and the arm is held to claude-a-1"
    assert row["main_model"] == "claude-a-1, claude-b-1"

    result = go(config)
    assert result["state"] == "complete" and script.exists()
    assert finished(config)[-1]["main_model"] == "claude-a-1"
    assert set(in_mlflow()["params.model_asked"]) == {"claude-a-1"}


def _with_gate(config):
    (config.parent / "gate.py").write_text("")
    return config


# ----------------------------------------------------------------- scoring ---


def test_the_agents_own_tests_are_kept_apart_from_the_hidden_ones(store, tmp_path):
    config = project(tmp_path / "p", arms='[[arms]]\nname = "a"\n',
                     top='own_tests = ["{python}", "-m", "unittest"]')
    agent_script(config, """
pathlib.Path("test_it.py").write_text("import unittest\\nclass T(unittest.TestCase):\\n def test(self): pass\\n")
print("{}")
""")
    result = go(config)
    row = finished(config)[0]
    assert row["own_tests_passed"] is True and row["passed"] is False
    assert "| 1 of 1 | 1 of 1 |" in result["markdown"]  # its tests pass, the hidden ones do not


def test_broken_hidden_tests_cost_nothing(store, tmp_path):
    config = project(tmp_path / "p")
    (config.parent / "tasks/median/score.py").write_text("print('oops')\n")
    with pytest.raises(experiment.ExperimentError, match="did not print a JSON object"):
        go(config)
    assert not (config.parent / "results/t/runs.jsonl").exists()


def test_hidden_tests_that_break_later_stop_the_experiment(store, tmp_path):
    config = project(tmp_path / "p", repeats=3)
    (config.parent / "tasks/median/score.py").write_text(
        "import pathlib, sys\n"
        "if pathlib.Path(sys.argv[1], 'test_stats.py').exists(): raise SystemExit('broken')\n"
        "print('{\"score\": 0}')\n")
    result = go(config)
    assert result["state"] == "scoring_failed" and result["done"] == 1
    assert finished(config)[0]["score"] is None and "gave no score" in result["markdown"]


# ------------------------------------------------------------ the command line ---


def test_the_answer_as_json(store, tmp_path):
    config = project(tmp_path / "p")
    result = subprocess.run([sys.executable, str(config.parent / "experiment.py"), "run", str(config),
                             "--cap", "5", "--max-runs", "1", "--json"],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    answer = json.loads(result.stdout)  # nothing else on standard output
    assert answer["state"] == "paused" and answer["done"] == 1 and answer["cap_usd"] == 5
    assert "1/2" in result.stderr

    config.write_text("name = 3", encoding="utf-8")
    result = subprocess.run([sys.executable, str(config.parent / "experiment.py"), "run", str(config),
                             "--json"], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 2 and json.loads(result.stdout)["state"] == "error"
