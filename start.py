#!/usr/bin/env python3
"""gradflo launcher.

    uv run start.py          start MLflow and JupyterLab, wired together
    uv run start.py check    smoke-test the environment and the templates

Settings come from the environment or an optional `.env` file (see
`.env.example`). This file uses only the standard library.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".gradflo"
OLD_STATE = ROOT / ".gradflow"  # the name before the project was renamed
TEMPLATES = ROOT / "templates"
HOST = "127.0.0.1"
WINDOWS = os.name == "nt"

# Talk to the local servers directly, even if the machine has an HTTP proxy set.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Templates that need an optional extra: template name -> (module, extra).
OPTIONAL = {"vision": ("torch", "vision"), "llm": ("openai", "llm")}


# --------------------------------------------------------------- helpers ---


def child_env() -> dict[str, str]:
    """The environment for everything start.py launches."""
    env = os.environ.copy()
    # Notebooks and scripts must reach the local MLflow server directly,
    # even on a machine that sends other traffic through an HTTP proxy.
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = ",".join(filter(None, [env.get(name), "127.0.0.1", "localhost"]))
    # MLflow prints emoji, which the default Windows text encoding cannot write
    # to a file or a pipe.
    env.setdefault("PYTHONUTF8", "1")
    return env


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines into the environment. Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def free_port(preferred: int) -> int:
    """Return `preferred` if it is free, otherwise the next free port."""
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((HOST, port))
            except OSError:
                continue
            return port
    sys.exit(f"No free port found in {preferred}-{preferred + 49}.")


def spawn(cmd: list[str], log: Path, env: dict[str, str]) -> subprocess.Popen:
    """Start a background process in its own group, logging to a file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    with log.open("ab") as out:
        return subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=env, cwd=ROOT, **kwargs,
        )


def stop(*procs: subprocess.Popen | None) -> None:
    """Stop processes started by spawn(), including their children."""
    # A second Ctrl-C must not interrupt the clean-up and leave servers behind.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)

    running = [p for p in procs if p is not None and p.poll() is None]
    for force in (False, True):
        for proc in running:
            if proc.poll() is not None:
                continue
            if WINDOWS:
                subprocess.run(
                    ["taskkill", "/T", "/PID", str(proc.pid)] + (["/F"] if force else []),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 8
        for proc in running:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass


def tail(log: Path, lines: int = 25) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def wait_until_up(url: str, proc: subprocess.Popen, log: Path, name: str,
                  timeout: float = 180) -> None:
    """Block until `url` answers, or exit with the log if the process dies."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sys.exit(f"{name} stopped while starting. Last log lines:\n\n{tail(log)}")
        try:
            with LOCAL.open(url, timeout=3):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    stop(proc)
    sys.exit(f"{name} did not answer within {timeout:.0f}s. Last log lines:\n\n{tail(log)}")


def start_mlflow(state: Path, preferred_port: int, env: dict[str, str],
                 ) -> tuple[subprocess.Popen, str, Path]:
    """Start a local MLflow server that keeps its data under `state`."""
    state.mkdir(parents=True, exist_ok=True)
    # MLflow's background job workers (used by a few GenAI features in its UI)
    # take about 2 GB of memory. Off unless asked for in .env.
    env = {"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false", **env}
    port = free_port(preferred_port)
    uri = f"http://{HOST}:{port}"
    log = state / "logs" / "mlflow.log"
    proc = spawn(
        [
            sys.executable, "-m", "mlflow", "server",
            "--host", HOST, "--port", str(port), "--workers", "2",
            "--backend-store-uri", f"sqlite:///{(state / 'mlflow.db').as_posix()}",
            "--artifacts-destination", (state / "artifacts").as_uri(),
        ],
        log, env,
    )
    wait_until_up(f"{uri}/health", proc, log, "MLflow")
    return proc, uri, log


def migrate_state() -> None:
    """Carry local data over from the folder name used before the rename."""
    if OLD_STATE.is_dir() and not STATE.exists():
        OLD_STATE.rename(STATE)
        print(f"Moved {OLD_STATE.name}/ to {STATE.name}/ (the project was renamed).",
              flush=True)


def migrate_experiments(tracking_uri: str) -> None:
    """Rename experiments from before the rename, so old and new runs stay together."""
    try:
        found = api(tracking_uri, "experiments/search",
                    {"max_results": 1000, "view_type": "ALL"}).get("experiments", [])
        names = {e["name"] for e in found}
        for experiment in found:
            old = experiment["name"]
            new = "gradflo-" + old.removeprefix("gradflow-")
            if (old.startswith("gradflow-") and new not in names
                    and experiment.get("lifecycle_stage") == "active"):
                api(tracking_uri, "experiments/update",
                    {"experiment_id": experiment["experiment_id"], "new_name": new})
                print(f"Renamed experiment {old} to {new}.", flush=True)
    except (OSError, ValueError, KeyError) as error:  # never block startup on this
        print(f"Could not rename the old experiments: {error}", flush=True)


def jupyter_token(state: Path) -> str:
    """A login token that stays the same between restarts."""
    if os.environ.get("JUPYTER_TOKEN"):
        return os.environ["JUPYTER_TOKEN"]
    path = state / "jupyter_token"
    if not path.exists():
        state.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        path.chmod(0o600)
    return path.read_text(encoding="utf-8").strip()


def stop_on_signals() -> None:
    """Shut down cleanly when terminated or when the terminal is closed."""
    def handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)  # also when started in the background
    signal.signal(signal.SIGTERM, handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, handler)


# -------------------------------------------------------------------- up ---


def cmd_up(args: argparse.Namespace) -> int:
    env = child_env()
    mlflow_proc = jupyter_proc = None
    mlflow_log = None
    stop_on_signals()
    migrate_state()
    try:
        remote = env.get("MLFLOW_TRACKING_URI")
        if remote:
            tracking_uri = remote
        else:
            print("Starting MLflow ...", flush=True)
            port = int(env.get("MLFLOW_PORT", "5001"))
            mlflow_proc, tracking_uri, mlflow_log = start_mlflow(STATE, port, env)
            migrate_experiments(tracking_uri)
            env["MLFLOW_TRACKING_URI"] = tracking_uri

        print("Starting JupyterLab ...", flush=True)
        token = jupyter_token(STATE)
        port = free_port(int(env.get("JUPYTER_PORT", "8888")))
        env["JUPYTER_TOKEN"] = token
        jupyter_log = STATE / "logs" / "jupyter.log"
        jupyter_cmd = [
            sys.executable, "-m", "jupyterlab", "--no-browser",
            f"--ServerApp.ip={HOST}", f"--ServerApp.port={port}",
            "--ServerApp.port_retries=0", f"--ServerApp.root_dir={ROOT}",
        ]
        if not WINDOWS and os.geteuid() == 0:  # e.g. inside a container
            jupyter_cmd.append("--allow-root")
        jupyter_proc = spawn(jupyter_cmd, jupyter_log, env)
        wait_until_up(f"http://{HOST}:{port}/api", jupyter_proc, jupyter_log, "JupyterLab")
        lab_url = f"http://{HOST}:{port}/lab?token={token}"

        where = "remote, from MLFLOW_TRACKING_URI" if remote else "local"
        print(
            "\ngradflo is running\n\n"
            f"  JupyterLab  {lab_url}\n"
            f"  MLflow      {tracking_uri}  ({where})\n\n"
            f"  Data and logs are in {STATE.relative_to(ROOT)}/\n"
            "  To log from another terminal, set "
            f"MLFLOW_TRACKING_URI={tracking_uri}\n"
            "  Press Ctrl-C to stop.\n",
            flush=True,
        )
        if not args.no_browser:
            webbrowser.open(lab_url)

        watched = [("JupyterLab", jupyter_proc, jupyter_log)]
        if mlflow_proc is not None:
            watched.append(("MLflow", mlflow_proc, mlflow_log))
        while True:
            for name, proc, log in watched:
                if proc.poll() is not None:
                    print(f"{name} stopped unexpectedly. Last log lines:\n\n{tail(log)}")
                    return 1
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping ...", flush=True)
        return 0
    finally:
        stop(jupyter_proc, mlflow_proc)


# ----------------------------------------------------------------- check ---


def api(tracking_uri: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        f"{tracking_uri}/api/2.0/mlflow/{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with LOCAL.open(request, timeout=30) as response:
        return json.load(response)


def finished_runs_with_metrics(tracking_uri: str) -> dict[str, int]:
    """Experiment name -> number of finished runs that logged a metric."""
    experiments = api(tracking_uri, "experiments/search", {"max_results": 1000})
    counts: dict[str, int] = {}
    for experiment in experiments.get("experiments", []):
        runs = api(tracking_uri, "runs/search", {
            "experiment_ids": [experiment["experiment_id"]], "max_results": 1000,
        }).get("runs", [])
        counts[experiment["name"]] = sum(
            1 for run in runs
            if run["info"]["status"] == "FINISHED" and run["data"].get("metrics")
        )
    return counts


def run_step(label: str, cmd: list[str], env: dict[str, str], cwd: Path) -> bool:
    print(f"  {label} ... ", end="", flush=True)
    started = time.monotonic()
    result = subprocess.run(
        cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    seconds = time.monotonic() - started
    if result.returncode == 0:
        print(f"ok ({seconds:.0f}s)", flush=True)
        return True
    print(f"FAILED ({seconds:.0f}s)\n", flush=True)
    print("\n".join(result.stdout.splitlines()[-40:]), flush=True)
    return False


def cmd_check(args: argparse.Namespace) -> int:
    """Run every installed template against a throwaway MLflow server."""
    env = child_env()
    env.pop("MLFLOW_TRACKING_URI", None)  # never test against a real server
    env.update(GRADFLO_QUICK="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    stop_on_signals()

    templates = sorted(p for p in TEMPLATES.iterdir() if (p / "walkthrough.ipynb").exists())
    if args.only:
        templates = [p for p in templates if p.name in args.only]
    failed: list[str] = []
    skipped: list[str] = []
    ran: list[str] = []
    mlflow_proc = fake_llm = None

    with tempfile.TemporaryDirectory(prefix="gradflo-check-", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        try:
            print("Starting a temporary MLflow server ...", flush=True)
            mlflow_proc, tracking_uri, _ = start_mlflow(tmp_path / "state", 5101, env)
            env["MLFLOW_TRACKING_URI"] = tracking_uri

            for template in templates:
                name = template.name
                module, extra = OPTIONAL.get(name, (None, None))
                if module and importlib.util.find_spec(module) is None:
                    print(f"\n{name}: skipped (install it with `uv sync --extra {extra}`)")
                    skipped.append(name)
                    continue
                print(f"\n{name}:", flush=True)

                if name == "llm":
                    # Deterministic stand-in for a model, so no download is needed.
                    port = free_port(5201)
                    fake_llm = spawn(
                        [sys.executable, str(template / "fake_llm.py"), "--port", str(port)],
                        tmp_path / "fake_llm.log", env,
                    )
                    wait_until_up(f"http://{HOST}:{port}/health", fake_llm,
                                  tmp_path / "fake_llm.log", "fake LLM", timeout=30)
                    env.update(LLM_BASE_URL=f"http://{HOST}:{port}/v1",
                               LLM_API_KEY="not-needed", LLM_MODEL="fake")

                script = next(template / s for s in ("train.py", "evaluate.py")
                              if (template / s).exists())
                ok = run_step(script.name, [sys.executable, script.name], env, template)
                ok = ok and run_step(
                    "walkthrough.ipynb",
                    [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                     "--execute", "--ExecutePreprocessor.timeout=1800",
                     "--output-dir", str(tmp_path / "notebooks" / name), "walkthrough.ipynb"],
                    env, template,
                )
                (ran if ok else failed).append(name)

            counts = finished_runs_with_metrics(tracking_uri)
            print("\nRuns recorded in MLflow:")
            for name in ran:
                count = counts.get(f"gradflo-{name}", 0)
                print(f"  gradflo-{name}: {count}")
                if count == 0:
                    failed.append(f"{name} (no finished run with metrics in MLflow)")
        except KeyboardInterrupt:
            print("\nInterrupted.")
            return 130
        finally:
            stop(fake_llm, mlflow_proc)

    print()
    if skipped:
        print(f"Skipped: {', '.join(skipped)}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    if not ran:
        print("Nothing was checked.")
        return 1
    print(f"All good: {', '.join(ran)}")
    return 0


# ------------------------------------------------------------------ main ---


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start a local ML environment: JupyterLab + MLflow.")
    sub = parser.add_subparsers(dest="command")
    up = sub.add_parser("up", help="start MLflow and JupyterLab (the default)")
    check = sub.add_parser("check", help="smoke-test the environment and templates")
    check.add_argument("--only", nargs="+", metavar="TEMPLATE",
                       help="check only these templates")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open JupyterLab in the browser")
    up.add_argument("--no-browser", action="store_true", default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    args = parser.parse_args()

    if importlib.util.find_spec("mlflow") is None:
        sys.exit("The environment is not installed. Run this with uv:\n\n    uv run start.py")
    load_dotenv(ROOT / ".env")
    return cmd_check(args) if args.command == "check" else cmd_up(args)


if __name__ == "__main__":
    sys.exit(main())
