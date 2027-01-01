"""`gradflo new`: create a project in its own folder, with its own git history.

A project is a normal uv project that depends on gradflo. It holds one
template's files, so the work in it belongs to whoever created it and gradflo
updates like any other dependency.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from gradflo import __version__

PACKAGE = Path(__file__).resolve().parent
TEMPLATE_FILES = PACKAGE / "templates"
PROJECT_FILES = PACKAGE / "project"
SKIP = shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints", "data", "*.pyc")


class NewProjectError(Exception):
    """A problem the user can fix; shown as one line."""


@dataclass(frozen=True)
class Template:
    name: str
    summary: str
    script: str = "train.py"
    entry: str = "`load_data` function to use your own data."
    extra: str | None = None  # the gradflo extra with this template's libraries
    git: bool = False  # the script itself uses git


TEMPLATES = {t.name: t for t in (
    Template("regression", "predict a number"),
    Template("classification", "predict a class, with a hyperparameter sweep"),
    Template("feature-store", "predict late flights from an approved list of features",
             entry="`load_data` function, and `features/features.toml`, to use your own data."),
    Template("vision", "classify images with a small CNN (installs PyTorch)", extra="vision"),
    Template("llm", "prompt a language model, trace and score it", script="evaluate.py",
             entry="`PROMPTS`, and add your own examples to `tickets.csv`.", extra="llm"),
    Template("nursery", "grow an agent's prompt with evals, and keep its family tree",
             script="nursery.py",
             entry="`AGENT`, the model it grows a prompt for. `desk.py` is the example agent."),
    Template("agent-experiments", "run a coding agent many times and compare setups",
             script="experiment.py",
             entry="settings in `experiment.toml`, and add your own folders to `tasks/` and `arms/`.",
             git=True),
)}
DEFAULT_TEMPLATE = "regression"
PYTHON_VERSION = "3.13"  # uv installs it if the machine does not have it


def project_name(folder: Path) -> str:
    """A valid Python project name made from the folder's name."""
    name = re.sub(r"[^a-z0-9]+", "-", folder.name.lower()).strip("-")
    if not name:
        raise NewProjectError(
            f"{folder.name!r} has no letters or digits to name the project with.")
    if name == "gradflo":
        raise NewProjectError(
            "A project cannot be called gradflo, because it depends on gradflo. "
            "Choose another name.")
    return name


def compatible_range(version: str) -> str:
    """The releases a project accepts: this one and later ones that do not break it.

    Before 1.0 a minor release may break things, so 0.1.3 gives `>=0.1,<0.2`.
    From 1.0 on only a major release may, so 1.4.2 gives `>=1.4,<2`.
    """
    major, minor = (int(part) for part in version.split(".")[:2])
    upper = f"{major + 1}" if major else f"0.{minor + 1}"
    return f">={major}.{minor},<{upper}"


def gradflo_source() -> tuple[str, str | None]:
    """How a new project should depend on gradflo: (version range, uv source or None).

    A copy installed from PyPI (`uvx gradflo new`) pins the project to this
    release series, so the project only moves when its owner upgrades it. A
    copy installed from somewhere else (a git repository, a clone) makes a
    project that follows that place instead.
    """
    try:
        direct = json.loads(metadata.distribution("gradflo").read_text("direct_url.json") or "")
    except (metadata.PackageNotFoundError, ValueError):
        direct = None
    if not direct:
        return compatible_range(__version__), None

    url = direct["url"]
    if "vcs_info" in direct:
        source = f'git = "{url}"'
        revision = direct["vcs_info"].get("requested_revision")
        if revision:
            source += f', rev = "{revision}"'
    elif "dir_info" in direct:
        path = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
        source = f'path = "{path.as_posix()}"'
        if direct["dir_info"].get("editable"):
            source += ", editable = true"
    else:
        source = f'url = "{url}"'
    return "", f"gradflo = {{ {source} }}"


def pyproject(name: str, template: Template) -> str:
    version, source = gradflo_source()
    extra = f"[{template.extra}]" if template.extra else ""
    text = f'''[project]
name = "{name}"
version = "0.1.0"
description = "A machine learning project started from the gradflo {template.name} template."
readme = "README.md"
requires-python = ">=3.12"
# gradflo brings JupyterLab, MLflow and the usual libraries.
# Add your own with `uv add <name>`.
dependencies = [
    "gradflo{extra}{version}",
]

[dependency-groups]
# Drivers the MLflow server needs for Postgres and S3 (used by the Dockerfile).
server = ["gradflo[server]{version}"]
'''
    if source:
        text += f"\n[tool.uv.sources]\n{source}\n"
    return text


def fill(text: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def git_init(folder: Path, template: Template) -> str:
    """Give the project its own repository. Returns a line saying what happened."""
    if shutil.which("git") is None:
        return "git is not installed, so no repository was created."

    def git(*args: str) -> bool:
        return subprocess.run(["git", *args], cwd=folder, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    if not (git("init", "-b", "main") or git("init")):
        return "git init failed, so no repository was created."
    if git("add", "-A") and git("commit", "-m", f"Start from the gradflo {template.name} template"):
        return "A new git repository, with a first commit."
    return "A new git repository. Nothing is committed yet (git has no name and email set)."


def create(folder: Path, template: Template, *, git: bool = True) -> list[str]:
    """Write the project into `folder` and return lines describing what was made."""
    folder = folder.expanduser().resolve()
    name = project_name(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise NewProjectError(f"{folder} already exists and is not empty.")

    _, source = gradflo_source()
    values = {
        "name": name,
        "template": template.name,
        "script": template.script,
        "entry": template.entry,
        # uv needs git in the image when gradflo itself comes from a git repository.
        # So does a script that uses it.
        "docker_git": (
            "\nRUN apt-get update && apt-get install -y --no-install-recommends git \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            if template.git or (source and source.startswith("gradflo = { git")) else ""),
    }

    shutil.copytree(TEMPLATE_FILES / template.name, folder, ignore=SKIP, dirs_exist_ok=True)
    for source_name, target_name in (
        ("README.md", "README.md"), ("Dockerfile", "Dockerfile"),
        ("compose.yaml", "compose.yaml"), ("dockerignore", ".dockerignore"),
        ("env.example", ".env.example"), ("gitignore", ".gitignore"),
    ):
        text = (PROJECT_FILES / source_name).read_text(encoding="utf-8")
        (folder / target_name).write_text(fill(text, values), encoding="utf-8", newline="\n")
    (folder / "pyproject.toml").write_text(pyproject(name, template), encoding="utf-8",
                                           newline="\n")
    (folder / ".python-version").write_text(PYTHON_VERSION + "\n", encoding="utf-8",
                                            newline="\n")

    made = [f"Created {folder} from the {template.name} template."]
    if git:
        made.append(git_init(folder, template))
    return made


def choose_template() -> Template:
    """Ask which template to use. Without a terminal, use the default."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return TEMPLATES[DEFAULT_TEMPLATE]
    names = list(TEMPLATES)
    print("Which template?\n")
    for number, name in enumerate(names, 1):
        print(f"  {number}. {name:<15} {TEMPLATES[name].summary}")
    while True:
        try:
            answer = input(f"\nTemplate [1-{len(names)}, default 1]: ").strip().lower()
        except EOFError:
            answer = ""
        if not answer:
            return TEMPLATES[DEFAULT_TEMPLATE]
        if answer in TEMPLATES:
            return TEMPLATES[answer]
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return TEMPLATES[names[int(answer) - 1]]
        print(f"Type a number from 1 to {len(names)}, or a template's name.")
