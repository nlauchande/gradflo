"""The skills in skills/: valid files, and nothing in them that gradflo does not have."""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SKILLS = REPO / "skills"
NAMES = ["gradflo-experiment", "gradflo-model-tools"]
EXPERIMENT = SKILLS / "gradflo-experiment" / "scripts" / "experiment.py"
CALL_TOOL = SKILLS / "gradflo-model-tools" / "scripts" / "call_tool.py"


def text(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")


def test_every_skill_is_listed_in_the_readme():
    assert sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md")) == NAMES
    readme = (SKILLS / "README.md").read_text(encoding="utf-8")
    assert all(f"({name}/SKILL.md)" in readme for name in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_frontmatter_follows_the_agent_skills_format(name):
    _, head, body = text(name).split("---\n", 2)
    fields = dict(line.split(": ", 1) for line in head.splitlines())
    assert list(fields) == ["name", "description"]
    assert fields["name"] == name
    # Unquoted YAML: ": " or " #" inside the value would change its meaning.
    assert len(fields["description"]) <= 1024
    assert ": " not in fields["description"] and " #" not in fields["description"]
    assert len(body.splitlines()) < 500


@pytest.mark.parametrize("name", NAMES)
def test_scripts_a_skill_names_exist(name):
    named = set(re.findall(r"scripts/\w+\.py", text(name)))
    assert named == {f"scripts/{p.name}" for p in (SKILLS / name / "scripts").glob("*.py")}


def test_the_address_line_the_skills_wait_for_is_printed_by_start():
    source = (REPO / "gradflo" / "local.py").read_text(encoding="utf-8")
    assert "set MLFLOW_TRACKING_URI" in " ".join(re.sub(r'"\s*f?"', "", source).split())
    assert "stopped unexpectedly" in source


@pytest.mark.parametrize("template, settings", [
    ("regression", "model alpha n_estimators max_depth learning_rate seed run_name"),
    ("classification", "model alpha n_estimators max_depth learning_rate seed run_name"),
    ("vision", "epochs batch_size lr limit seed run_name"),
])
def test_settings_the_experiment_skill_names_are_arguments_of_train(template, settings):
    source = (REPO / "gradflo" / "templates" / template / "train.py").read_text(encoding="utf-8")
    train = next(node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "train")
    arguments = {a.arg for a in train.args.args + train.args.kwonlyargs}
    assert set(settings.split()) <= arguments


def test_what_the_model_tools_skill_says_is_in_the_server():
    source = (REPO / "gradflo" / "tools_server.py").read_text(encoding="utf-8")
    skill = text("gradflo-model-tools")
    for word in ("describe_model", "check_input", "explain_prediction", "answered_with_warnings",
                 "refused", "failed", "possible_classes", "seen_in_training", "not_for",
                 "--show", "--config", "No tracking store", "tool_calls.jsonl", "reference"):
        assert word in skill and word in source, word


# ------------------------------------------------------- the experiment script ---

TRAIN = '''
import mlflow
EXPERIMENT = "stub"

def train(model="boosting", *, n_estimators=200, learning_rate=0.1, seed=42, run_name=None):
    score = {scores} - (0.2 if n_estimators == 1 else 0) + seed % 7 / 1000
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({{"model": model, "seed": seed}})
        mlflow.log_metric("roc_auc", score)
    return run.info.run_id
'''


@pytest.fixture
def experiment(tmp_path):
    """Run the script next to a train.py that scores what the test says it should."""
    def run(step: str, scores: str, change=lambda script: script) -> subprocess.CompletedProcess:
        (tmp_path / "train.py").write_text(TRAIN.format(scores=scores), encoding="utf-8")
        script = change(EXPERIMENT.read_text(encoding="utf-8"))
        (tmp_path / "experiment.py").write_text(script, encoding="utf-8")
        store = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
        return subprocess.run(
            [sys.executable, "experiment.py", step], cwd=tmp_path, capture_output=True,
            encoding="utf-8", env={**os.environ, "MLFLOW_TRACKING_URI": store,
                                   "MLFLOW_DISABLE_TELEMETRY": "true"})
    return run


def test_experiment_finds_a_real_difference_and_reuses_its_runs(experiment):
    better = '0.95 if model == "logreg" else 0.90'
    assert "The measurement works" in experiment("check", better).stdout
    first, again = experiment("full", better).stdout, experiment("full", better).stdout
    assert "Result: the variant is better" in first and "20 new, 0 read back" in first
    assert "0 new, 20 read back" in again
    assert first.split("\nRuns:")[0] == again.split("\nRuns:")[0]
    report = experiment("report", better).stdout
    assert "variant: 10 finished of 13 planned" in report  # `small` has not been run


def test_experiment_does_not_call_equal_scores_a_difference(experiment):
    result = experiment("full", "0.90")
    assert "Result: no clear difference" in result.stdout, result.stderr


def test_experiment_stops_when_the_broken_setup_is_not_caught(experiment):
    result = experiment("check", "0.90 + (0.2 if n_estimators == 1 else 0)")
    assert result.returncode == 1 and "Do not go on" in result.stdout, result.stderr


def test_experiment_does_not_count_one_fixed_split_as_many(experiment):
    result = experiment("full", '(0.95 if model == "logreg" else 0.90) - seed % 7 / 1000')
    assert result.returncode == 1 and "one test and not several" in result.stderr, result.stdout


def test_experiment_refuses_to_compare_a_setup_with_itself(experiment):
    result = experiment("full", "0.90", lambda s: s.replace('"logreg"}', '"boosting"}'))
    assert result.returncode == 1 and "must differ" in result.stderr


def test_experiment_starts_no_run_when_the_time_is_used_up(experiment):
    result = experiment("small", "0.90", lambda s: s.replace("MAX_MINUTES = 15 ", "MAX_MINUTES = 0 "))
    assert result.returncode == 1 and "there is no result" in result.stderr


# -------------------------------------------------------- the one-call client ---

SERVER = '''
import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

async def list_tools(ctx, params):
    return types.ListToolsResult(tools=[types.Tool(name="predict", input_schema={"type": "object"})])

async def call_tool(ctx, params):
    got = {"name": params.name, "arguments": params.arguments}
    return types.CallToolResult(content=[], structured_content=got)

async def main():
    server = Server("echo", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

anyio.run(main)
'''


def test_call_tool_uses_the_named_entry(tmp_path):
    (tmp_path / "server.py").write_text(SERVER, encoding="utf-8")
    config = tmp_path / ".mcp.json"
    config.write_text(json.dumps({"mcpServers": {
        "other": {"command": "does-not-exist"},
        "mine": {"command": sys.executable, "args": [str(tmp_path / "server.py")]}}}))

    def call(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(CALL_TOOL), str(config), *arguments],
                              capture_output=True, encoding="utf-8")

    assert json.loads(call("mine", "predict", '{"inputs": {"a": 1}}').stdout) == {
        "name": "predict", "arguments": {"inputs": {"a": 1}}}
    missing = call("nobody", "list")
    assert missing.returncode == 1 and "It has: other, mine" in missing.stderr
    broken = call("other", "list")
    assert broken.returncode == 1 and broken.stderr.startswith("No answer from other")
