"""The folder each run works in, and the programs that look at the result.

Hidden tests, gates and the agent's own tests all run in processes of their own,
on the workspace, after the agent has stopped.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import agents
from config import Arm, ExperimentError, Source, Task

GUIDANCE = ("CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", ".claude")


def git(*args: str, env: dict | None = None, check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false",
         "-c", f"core.hooksPath={os.devnull}", *args],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
        errors="replace", env={**os.environ, **(env or {})})
    if check and result.returncode:
        raise ExperimentError(f"git {args[-1]}: {result.stderr.strip()[-300:]}")
    return result.stdout if result.returncode == 0 else ""


def delete(folder: Path) -> None:
    """Delete a workspace. Git makes its files read-only, which stops Windows."""
    def writable(function, path, _):
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700)
            function(path)

    shutil.rmtree(folder, onexc=writable)


def digest(folder_or_file: Path) -> str:
    """A hash of a file, or of every file in a folder and its name."""
    total = hashlib.sha256()
    files = ([folder_or_file] if folder_or_file.is_file() else
             sorted(p for p in folder_or_file.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts))
    for file in files:
        name = file.relative_to(folder_or_file).as_posix() if folder_or_file.is_dir() else ""
        total.update(f"{name}\0".encode() + hashlib.sha256(file.read_bytes()).digest())
    return total.hexdigest()[:16]


class Sources:
    """Fetches commits of git repositories, and keeps them in .gradflo/sources/."""

    def __init__(self, root: Path):
        self.cache = root / ".gradflo" / "sources"

    def _mirror(self, repo: str) -> Path:
        path = self.cache / (hashlib.sha256(repo.encode()).hexdigest()[:16] + ".git")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(f".{uuid.uuid4().hex[:8]}")
            git("clone", "--quiet", "--mirror", repo, str(part))
            part.rename(path)
        return path

    def pin(self, source: Source) -> str:
        """What exactly this source is: a commit, or a hash of the folder."""
        if source.repo:
            mirror = f"--git-dir={self._mirror(source.repo)}"
            git(mirror, "fetch", "--quiet", "--prune")
            commit = git(mirror, "rev-parse", "--verify", "--quiet", source.ref + "^{commit}",
                         check=False).strip()
            if not commit:
                raise ExperimentError(f"{source.repo} has no commit, tag or branch {source.ref}.")
            return commit
        return digest(source.files) if source.files else "none"

    def lay(self, source: Source, pin: str, workspace: Path) -> None:
        """Put the source's files in the workspace, over what is there."""
        for path in source.remove:
            target = workspace / path
            shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
        if source.repo:
            mirror = self._mirror(source.repo)
            with tempfile.TemporaryDirectory(prefix="index-") as tmp:
                git(f"--git-dir={mirror}", f"--work-tree={workspace}", "checkout", pin, "--",
                    *(source.paths or ["."]), env={"GIT_INDEX_FILE": str(Path(tmp) / "index")})
        elif source.files:
            for name in source.paths or ["."]:
                origin, target = source.files / name, workspace / name
                if origin.is_dir():
                    shutil.copytree(origin, target, symlinks=True, dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("__pycache__", ".git"))
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(origin, target)


@contextlib.contextmanager
def workspace_for(sources: Sources, arm: Arm, arm_pin: str, task: Task, task_pin: str):
    """A fresh folder with the task's files, then the arm's on top, as a git
    repository with one commit. It is outside this project, so the agent does
    not come across the project's own guidance or the hidden tests. Yields the
    folder and a function that returns the changes made in it as a patch."""
    base, aside = (Path(tempfile.mkdtemp(prefix="work-")).resolve() for _ in range(2))
    workspace = base / "project"
    workspace.mkdir()
    try:
        for folder in (base, *base.parents):
            for name in GUIDANCE:
                # The home folder has a .claude of its own, which agents are told to skip.
                if (folder / name).exists() and folder != Path.home():
                    raise ExperimentError(f"{folder / name} would reach every arm. Move it, or set "
                                          "TMPDIR to a folder that has no agent guidance above it.")
        sources.lay(task.start, task_pin, workspace)
        sources.lay(arm.files, arm_pin, workspace)
        who = {f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER")
               for key, value in (("NAME", "start"), ("EMAIL", "start@example.com"))}
        # One repository for the agent, and one kept aside to work out the patch.
        for repository in (workspace / ".git", aside / "start.git"):
            at = (f"--git-dir={repository}", f"--work-tree={workspace}")
            git(*at, "init", "--quiet")
            git(*at, "add", "--all")
            git(*at, "commit", "--quiet", "--allow-empty", "-m", "Start", env=who)

        def changes() -> str:
            git(*at, "add", "--all", check=False)
            return git(*at, "diff", "--cached", "--binary", "HEAD", check=False)

        yield workspace, changes
    finally:
        for folder in (base, aside):
            delete(folder)


class ToolError(Exception):
    """A scorer or a gate that did not give an answer."""


def ask(script: Path, workspace: Path, timeout: float) -> dict:
    """Run a scorer or a gate on a workspace: it gets the folder as its argument
    and prints a JSON object on its last line."""
    try:
        result = subprocess.run(
            [sys.executable, str(script), str(workspace)], cwd=workspace.parent,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
            env={**agents.clean_env(), "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        raise ToolError(f"{script.name} gave no answer in {timeout:g} seconds") from None
    if result.returncode:
        raise ToolError(f"{script.name} ended with exit code {result.returncode}: "
                        f"{result.stderr.strip()[-300:]}")
    try:
        answer = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        answer = None
    if not isinstance(answer, dict):
        raise ToolError(f"{script.name} did not print a JSON object on its last line")
    return answer


def score(task: Task, workspace: Path, timeout: float) -> dict:
    """The hidden tests: {"score": 0 to 1, "checks": {"name": true or false}}."""
    try:
        answer = ask(task.score, workspace, timeout)
        value = answer.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ToolError(f"{task.score.name} gave the score {value!r}, not a number from 0 to 1")
    except ToolError as exc:
        return {"score": None, "checks": {}, "error": str(exc)}
    checks = {str(k): bool(v) for k, v in (answer.get("checks") or {}).items()}
    return {"score": float(value), "checks": checks, "error": ""}


def ask_gate(gate: Path, workspace: Path, timeout: float) -> dict:
    """The gate: {"pass": true or false, "feedback": "...", "cost_usd": 0.0}."""
    answer = ask(gate, workspace, timeout)
    if not isinstance(answer.get("pass"), bool):
        raise ToolError(f"{gate.name} did not say \"pass\": true or false")
    return {"pass": answer["pass"], "feedback": str(answer.get("feedback") or ""),
            "cost_usd": float(answer.get("cost_usd") or 0)}


def run_own_tests(command: list[str], workspace: Path, timeout: float) -> tuple[bool | None, str]:
    """Whether the tests the agent wrote pass, and what they printed. None when
    there are none: pytest and unittest both answer 5 to that."""
    if not command:
        return None, ""
    command = [sys.executable if part == "{python}" else part for part in command]
    try:
        result = subprocess.run(command, cwd=workspace, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout,
                                env=agents.clean_env())
    except subprocess.TimeoutExpired:
        return False, f"no answer after {timeout:g} seconds"
    except OSError as exc:
        raise ExperimentError(f"`own_tests` could not start: {exc}") from None
    return None if result.returncode == 5 else result.returncode == 0, result.stdout[-20_000:]
