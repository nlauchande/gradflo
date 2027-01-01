"""`gradflo new` and the project-relative parts of `gradflo start` and `check`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib

import pytest

from gradflo import cli, local, scaffold


class FakeDistribution:
    def __init__(self, direct_url):
        self.direct_url = direct_url

    def read_text(self, name):
        assert name == "direct_url.json"
        return None if self.direct_url is None else json.dumps(self.direct_url)


def installed_from(monkeypatch, direct_url):
    monkeypatch.setattr(scaffold.metadata, "distribution",
                        lambda name: FakeDistribution(direct_url))


GIT = {"url": "https://github.com/nlauchande/gradflo", "vcs_info": {"vcs": "git", "commit_id": "abc"}}


@pytest.mark.parametrize("name", list(scaffold.TEMPLATES))
def test_new_writes_a_complete_project(name, tmp_path, monkeypatch):
    installed_from(monkeypatch, GIT)
    template = scaffold.TEMPLATES[name]
    folder = tmp_path / "My Project"

    scaffold.create(folder, template, git=False)

    files = {p.name for p in folder.iterdir()}
    assert {template.script, "walkthrough.ipynb", "pyproject.toml", "README.md", ".gitignore",
            ".env.example", ".python-version", "Dockerfile", "compose.yaml",
            ".dockerignore"} <= files
    assert not (folder / ".git").exists()
    # Every text file, also in the folders inside. The feature store's tables are not text.
    for path in (p for p in folder.rglob("*") if p.is_file() and p.suffix != ".parquet"):
        assert "{{" not in path.read_text(encoding="utf-8"), path.name

    project = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["name"] == "my-project"
    extra = f"[{template.extra}]" if template.extra else ""
    assert project["project"]["dependencies"] == [f"gradflo{extra}"]
    assert project["tool"]["uv"]["sources"]["gradflo"] == {"git": GIT["url"]}
    assert "apt-get install -y --no-install-recommends git" in (folder / "Dockerfile").read_text()
    assert f'CMD ["python", "{template.script}"]' in (folder / "Dockerfile").read_text()
    # `gradflo check` finds the project's own script and notebook.
    assert local.find_templates(folder) == [folder]


@pytest.mark.parametrize("direct_url, requirement, source", [
    (None, "gradflo" + scaffold.compatible_range(scaffold.__version__), None),
    (GIT, "gradflo", {"git": GIT["url"]}),
    ({**GIT, "vcs_info": {"vcs": "git", "commit_id": "abc", "requested_revision": "v1"}},
     "gradflo", {"git": GIT["url"], "rev": "v1"}),
    ({"url": "file:///src/gradflo", "dir_info": {"editable": True}},
     "gradflo", {"path": "/src/gradflo", "editable": True}),
    ({"url": "https://example.com/gradflo-1.0-py3-none-any.whl", "archive_info": {}},
     "gradflo", {"url": "https://example.com/gradflo-1.0-py3-none-any.whl"}),
])
def test_a_project_gets_gradflo_from_where_gradflo_came_from(
        direct_url, requirement, source, tmp_path, monkeypatch):
    if source and "path" in source and local.WINDOWS:
        pytest.skip("POSIX path")
    installed_from(monkeypatch, direct_url)
    scaffold.create(tmp_path / "p", scaffold.TEMPLATES["regression"], git=False)
    project = tomllib.loads((tmp_path / "p" / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["dependencies"] == [requirement]
    assert project.get("tool", {}).get("uv", {}).get("sources", {}).get("gradflo") == source
    assert ("apt-get" in (tmp_path / "p" / "Dockerfile").read_text()) == bool(
        source and "git" in source)


@pytest.mark.parametrize("version, expected", [
    ("0.1.0", ">=0.1,<0.2"),
    ("0.1.7", ">=0.1,<0.2"),
    ("0.12.3", ">=0.12,<0.13"),
    ("1.4.2", ">=1.4,<2"),
])
def test_a_project_accepts_releases_that_do_not_break_it(version, expected):
    assert scaffold.compatible_range(version) == expected


def test_the_version_is_the_one_in_pyproject():
    root = scaffold.PACKAGE.parent
    declared = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert scaffold.__version__ == declared["project"]["version"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_new_makes_its_own_git_repository(tmp_path, monkeypatch, capsys):
    for key, value in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)

    assert cli.main(["new", "churn", "--template", "classification"]) == 0

    out = capsys.readouterr().out
    assert "uv run gradflo start" in out
    folder = tmp_path / "churn"

    def git(*args):
        return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True,
                              check=True).stdout.strip()

    assert os.path.samefile(git("rev-parse", "--show-toplevel"), folder)
    assert git("log", "--format=%s") == "Start from the gradflo classification template"
    assert git("status", "--porcelain") == ""
    assert "train.py" in git("ls-files")

    # What MLflow makes when someone trains outside gradflo's JupyterLab.
    (folder / "mlflow.db").write_text("runs")
    (folder / "mlruns" / "1").mkdir(parents=True)
    (folder / "mlruns" / "1" / "model.pkl").write_text("model")
    assert git("status", "--porcelain") == ""


def test_new_refuses_a_folder_with_files_in_it(tmp_path, capsys):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "notes.txt").write_text("mine")
    assert cli.main(["new", str(tmp_path / "taken"), "-t", "regression", "--no-git"]) == 2
    assert "not empty" in capsys.readouterr().err
    assert [p.name for p in (tmp_path / "taken").iterdir()] == ["notes.txt"]


def test_new_refuses_the_name_gradflo(tmp_path, capsys):
    assert cli.main(["new", str(tmp_path / "gradflo"), "-t", "regression", "--no-git"]) == 2
    assert "Choose another name" in capsys.readouterr().err
    assert not (tmp_path / "gradflo").exists()


def test_new_uses_the_default_template_without_a_terminal(tmp_path, capsys):
    assert cli.main(["new", str(tmp_path / "p"), "--no-git"]) == 0
    assert "regression template" in capsys.readouterr().out


def test_project_root_is_the_nearest_folder_with_a_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "a" / "b").mkdir(parents=True)
    assert local.project_root(tmp_path / "a" / "b") == tmp_path.resolve()
    assert local.project_root(tmp_path) == tmp_path.resolve()


def test_check_finds_every_bundled_template():
    found = {p.name for p in local.find_templates(scaffold.TEMPLATE_FILES)}
    assert found == set(scaffold.TEMPLATES)


def test_dotenv_of_the_project_applies_to_deploy(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / ".env").write_text("AWS_DEFAULT_REGION=eu-west-3\n")
    try:
        assert cli.main(["deploy", "models:/m/1", "--mode", "realtime", "--target", "sagemaker",
                         "--dry-run"]) == 0
        assert "eu-west-3" in capsys.readouterr().out
    finally:
        os.environ.pop("AWS_DEFAULT_REGION", None)


def test_mlflow_runs_as_one_process(tmp_path, monkeypatch):
    """With two, requests were lost now and then, mostly on Windows."""
    started = []
    monkeypatch.setattr(local, "spawn", lambda cmd, *args: started.append(cmd))
    monkeypatch.setattr(local, "wait_until_up", lambda *args: None)
    local.start_mlflow(tmp_path, 5601, {}, tmp_path)
    command = started[0]
    assert command[command.index("--workers") + 1] == "1"
