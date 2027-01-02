"""Copies the record of an experiment to MLflow: runs, traces and scores."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")  # one run at a time; no queue

import mlflow
from mlflow import MlflowClient
from mlflow.entities import AssessmentError, AssessmentSource, Metric, Param, SpanType

import agents
import harnesses
from config import Experiment
from record import Record

EXPERIMENT_PREFIX = "gradflo-agents-"  # one MLflow experiment for each of yours
MEASURED = ("score", "passed", "own_tests_passed", "attempts", "cost_usd", "total_tokens",
            "input_tokens", "cached_tokens", "output_tokens", "seconds", "turns", "tool_calls",
            "permission_denials")
SCORER = AssessmentSource(source_type="CODE", source_id="score.py")
OWN_TESTS = AssessmentSource(source_type="CODE", source_id="own_tests")


def _ms(moment: str) -> int:
    return int(datetime.fromisoformat(moment).timestamp() * 1000)


def _clip(value, limit: int = 20_000):
    """Long tool output is cut in the trace; the transcript has all of it."""
    text = value if isinstance(value, str) else json.dumps(value)
    return value if len(text) <= limit else text[:limit] + f" ... ({len(text) - limit} more)"


class Tracker:
    """Copies the record to MLflow. Runs that are already there are skipped, so
    it can be used on a new, empty MLflow server at any time."""

    def __init__(self, experiment: Experiment, record: Record):
        self.record, self.plan = record, record.plan
        self.client = MlflowClient()
        self.uri = mlflow.get_tracking_uri()
        self.name = EXPERIMENT_PREFIX + experiment.name
        self.experiment_id = mlflow.set_experiment(self.name).experiment_id
        parents = self._search("gradflo.role = 'experiment'")
        self.parent = parents[0].info.run_id if parents else self.client.create_run(
            self.experiment_id, run_name=experiment.name, start_time=_ms(self.plan["created"]),
            tags=self._tags("experiment")).info.run_id

    def _tags(self, role: str) -> dict[str, str]:
        tags = {"gradflo.experiment": self.plan["id"], "gradflo.role": role}
        if self.plan["project_commit"]:
            tags["mlflow.source.git.commit"] = self.plan["project_commit"]
        return tags

    def _search(self, where: str) -> list:
        found, token = [], None
        while True:
            page = self.client.search_runs(
                [self.experiment_id], page_token=token, max_results=1000,
                filter_string=f"tags.`gradflo.experiment` = '{self.plan['id']}' and "
                              + where.replace("gradflo.role", "tags.`gradflo.role`"))
            found += page
            token = page.token
            if not token:
                return found

    def sync(self) -> int:
        """Add the runs MLflow does not have yet. Returns how many were added."""
        there = {}
        for run in self._search("gradflo.role = 'run'"):
            if run.data.tags.get("gradflo.complete") == "true":
                there[run.data.tags["gradflo.key"]] = run.info.run_id
            else:  # a copy that was cut off
                self.client.delete_run(run.info.run_id)
        added = 0
        for row in self.record.finished():
            key = self.record.run_folder(row).name
            if key not in there:
                self._add(row, key)
                added += 1
        return added

    def _add(self, row: dict, key: str) -> None:
        plan = self.plan["definition"]
        folder = self.record.run_folder(row)
        client = self.client
        about = {
            "arm": row["arm"], "task": row["task"], "repeat": row["repeat"], "take": row["take"],
            "arm_version": plan["arms"][row["arm"]]["version"],
            "gate_version": plan["arms"][row["arm"]]["gate"],
            "task_version": plan["tasks"][row["task"]]["version"],
            "prompt_version": plan["tasks"][row["task"]]["prompt"],
            "score_version": plan["tasks"][row["task"]]["score"],
            "harness": plan["arms"][row["arm"]]["harness"], "agent_version": row["agent_version"],
            "model": row["model"] or plan["arms"][row["arm"]]["model"],
            "model_asked": plan["arms"][row["arm"]]["model"], "main_model": row["main_model"],
            "max_usd": row["max_usd"],
        }
        started = _ms(row["started"])
        measured = [Metric(name, float(row[name]), started, 0) for name in MEASURED
                    if row.get(name) is not None]
        measured += [Metric("check/" + re.sub(r"[^\w\-. /]", "_", name), float(passed), started, 0)
                     for name, passed in row["checks"].items()]
        for number, attempt in enumerate(row["attempt_log"], 1):  # drawn as a line over attempts
            measured += [Metric(f"attempt/{name}", float(attempt[name]), started, number)
                         for name in ("cost_usd", "seconds", "gate_passed") if attempt[name] is not None]
        run_id = client.create_run(
            self.experiment_id, run_name=f"{row['arm']} / {row['task']} / {row['repeat']}",
            start_time=started,
            tags={**self._tags("run"), "gradflo.key": key, "state": row["state"],
                  "arm": row["arm"], "task": row["task"], "mlflow.parentRunId": self.parent},
        ).info.run_id
        client.log_batch(run_id, metrics=measured,
                         params=[Param(name, str(value)) for name, value in about.items() if value != ""])
        if folder.is_dir():
            client.log_artifacts(run_id, str(folder))
            if row["attempt_log"]:
                self._trace(row, folder, run_id)
        status = {harnesses.COMPLETED: "FINISHED", harnesses.FAILED: "FAILED",
                  harnesses.UNAVAILABLE: "FAILED"}.get(row["state"], "KILLED")
        client.set_terminated(run_id, status, end_time=_ms(row["ended"]))
        client.set_tag(run_id, "gradflo.complete", "true")

    def _trace(self, row: dict, folder: Path, run_id: str) -> None:
        """A trace made from the transcripts: each attempt with its prompt, model
        messages and tool calls, and what the gate said. Nothing has to be
        installed in the workspace for it."""
        def ns(moment: str) -> int:
            return _ms(moment) * 1_000_000

        root = mlflow.start_span_no_context(
            f"{row['arm']} / {row['task']}", span_type=SpanType.AGENT, start_time_ns=ns(row["started"]),
            # The repeat is an input so that MLflow can tell the repeats of a task apart.
            inputs={"task": row["task"], "repeat": row["repeat"]},
            metadata={"mlflow.sourceRun": run_id},
            tags={"arm": row["arm"], "task": row["task"], "state": row["state"]})
        if row["total_tokens"]:
            root.set_attribute("mlflow.chat.tokenUsage", {
                "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
                "total_tokens": row["total_tokens"], "cache_read_input_tokens": row["cached_tokens"]})
        if row["cost_usd"] is not None:
            root.set_attribute("mlflow.llm.cost", {"total_cost": row["cost_usd"]})
        harness = harnesses.HARNESSES[self.plan["definition"]["arms"][row["arm"]]["harness"]]
        for number, attempt in enumerate(row["attempt_log"], 1):
            here = folder / f"attempt-{number}"
            start, end = ns(attempt["started"]), ns(attempt["ended"])
            prompt = {"prompt": (here / "prompt.txt").read_text(encoding="utf-8")}
            span = mlflow.start_span_no_context(
                f"attempt {number}", span_type=SpanType.AGENT, parent_span=root, start_time_ns=start,
                inputs=prompt)
            by_tool = {}
            first = prompt  # what the agent's first message answers
            for step in harness.read_steps(agents.read_events(here / "transcript.jsonl"), start, end):
                given = step["input"]
                if step["kind"] == "model" and not step["parent"] and first:
                    given, first = given or first, None
                child = mlflow.start_span_no_context(
                    step["name"], span_type=SpanType.TOOL if step["kind"] == "tool" else SpanType.LLM,
                    parent_span=by_tool.get(step["parent"], span), inputs=_clip(given),
                    start_time_ns=step["start"])
                child.set_outputs(_clip(step["output"]))
                child.end(end_time_ns=step["end"], status="ERROR" if step["error"] else "OK")
                if step["id"]:
                    by_tool[step["id"]] = child
            span.set_outputs({k: attempt[k] for k in ("state", "error", "cost_usd")})
            span.end(end_time_ns=end, status="OK" if attempt["state"] == harnesses.COMPLETED else "ERROR")
            if attempt["gate_passed"] is not None:
                gate = mlflow.start_span_no_context(
                    "gate", span_type=SpanType.EVALUATOR, parent_span=root, start_time_ns=end)
                gate.set_outputs({"pass": attempt["gate_passed"], "feedback": attempt["feedback"]})
                gate.end(end_time_ns=end + int(attempt["gate_seconds"] * 1e9))
        root.set_outputs({"state": row["state"], "error": row["error"], "cost_usd": row["cost_usd"]})
        root.end(end_time_ns=ns(row["ended"]),
                 status="OK" if row["state"] == harnesses.COMPLETED else "ERROR")
        if row["state"] in harnesses.COUNTED:
            missed = [name for name, passed in row["checks"].items() if not passed]
            mlflow.log_feedback(
                trace_id=root.trace_id, name="score", value=row["score"], source=SCORER,
                rationale=f"Did not pass: {', '.join(missed)}" if missed else None,
                error=(AssessmentError("SCORE_FAILED", row["score_error"])
                       if row["score"] is None else None))
            if row["own_tests_passed"] is not None:
                mlflow.log_feedback(trace_id=root.trace_id, name="own_tests",
                                    value=row["own_tests_passed"], source=OWN_TESTS)

    def report(self, result: dict, folder: Path) -> None:
        """Attach the report to the experiment's own run."""
        for name in ("report.md", "report.json", "scores.png", "runs.csv"):
            if (folder / name).exists():
                self.client.log_artifact(self.parent, str(folder / name))
        self.client.log_metric(self.parent, "spent_usd", result["spent_usd"])
        self.client.log_metric(self.parent, "runs_done", result["done"])
        for c in result["comparisons"]:
            for name in ("difference", "spread", "p_value"):
                if math.isfinite(c[name]):
                    self.client.log_metric(
                        self.parent, f"{c['metric']}/{c['arm']}_vs_{c['versus']}/{name}", c[name])
        if result["done"] >= result["planned"]:
            self.client.set_terminated(self.parent)
        else:
            self.client.update_run(self.parent, status="RUNNING")

    def evaluation_runs(self, arms: list[str]) -> dict[str, str]:
        """One MLflow evaluation run for each arm, to put arms side by side in
        the Evaluation runs tab. Makes new ones each time."""
        @mlflow.genai.scorer(name="hidden_tests")
        def hidden_tests(trace):
            return next(a.value for a in trace.info.assessments if a.name == "score")

        for run in self._search("gradflo.role = 'evaluation'"):
            self.client.delete_run(run.info.run_id)
        traces: dict[str, list] = {arm: [] for arm in arms}
        for trace in mlflow.search_traces(locations=[self.experiment_id], return_type="list"):
            scored = [a for a in trace.info.assessments if a.name == "score" and a.error is None]
            if scored and trace.info.tags.get("arm") in traces:
                traces[trace.info.tags["arm"]].append(trace)
        made = {}
        for arm, chosen in traces.items():
            if chosen:
                with (contextlib.redirect_stdout(sys.stderr),
                      mlflow.start_run(run_name=f"evaluation: {arm}", tags=self._tags("evaluation"))):
                    made[arm] = mlflow.genai.evaluate(data=chosen, scorers=[hidden_tests]).run_id
        return made
