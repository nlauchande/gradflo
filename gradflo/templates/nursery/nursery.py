"""Agent nursery: grow an agent's prompt with evals.

    Seed      a weak first prompt                        prompts/v0.md
    Sprout    a stronger model writes variants of the best prompt so far
    Prune     score them on cases/train.jsonl, keep one only if it clearly wins
    Harden    test the survivor on cases/unseen.jsonl; what it fails becomes
              new training cases
    Graduate  your sign-off. Nothing here does it for you.

Prompts are files in `prompts/` and every stage ends in a git commit, so git
is the master copy. Every scoring pass is an MLflow run. `tree.json` is the
family tree: each version, its parent, its score and why it was kept or
dropped.

    python nursery.py              practice run: a stub in place of every model
    python nursery.py evals        can the cases tell a stub, the agent's model
                                   and a stronger model apart? Run this first.
    python nursery.py grow         seed, then sprout, prune and harden
    python nursery.py tree         print the family tree and write tree.html
    python nursery.py graduate     sign off the current best prompt

Real runs call models through Claude Code (the `claude` command, signed in),
so they use your Claude plan and need no API key. The example agent, its cases
and how a reply is graded are in `desk.py`; swap that file for your own agent.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow

import desk as task  # the agent being grown: message(), grade(), stub()

# The model the prompt is grown for, a stronger one to check the evals against,
# and the one that writes variants. "/no-thinking" turns extended thinking off.
AGENT = os.environ.get("NURSERY_AGENT", "claude-haiku-4-5/no-thinking")
STRONGER = os.environ.get("NURSERY_STRONGER", "haiku")
GARDENER = os.environ.get("NURSERY_GARDENER", "sonnet")

EXPERIMENT = "gradflo-nursery"
SURE = 0.9  # how sure a prompt must be better than its parent to be kept
QUICK = os.environ.get("GRADFLO_QUICK") == "1"  # `gradflo check` sets this


class NurseryError(Exception):
    """A problem the user can fix; shown as one line."""


class Garden:
    """A project folder: prompts/, cases/ and tree.json."""

    def __init__(self, root: Path, *, practice: bool = False):
        self.root = root
        self.practice = practice
        self.prompts = root / "prompts"
        self.cases = root / "cases"
        self.tree_file = root / "tree.json"
        self.cache_file = root / ".gradflo" / "nursery" / "replies.jsonl"
        self.agent = "stub" if practice else AGENT
        self.stronger = "stub" if practice else STRONGER
        self.gardener = "stub" if practice else GARDENER
        self.tree = (json.loads(self.tree_file.read_text(encoding="utf-8"))
                     if self.tree_file.exists() else {"leader": None, "prompts": {}, "log": []})
        self.cache: dict[str, dict] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row

    # ------------------------------------------------------------ files ---

    def save(self) -> None:
        self.tree_file.write_text(json.dumps(self.tree, indent=1) + "\n", encoding="utf-8",
                                  newline="\n")

    def prompt(self, name: str) -> str:
        return (self.prompts / f"{name}.md").read_text(encoding="utf-8").strip()

    def read(self, which: str) -> list[dict]:
        return task.read_cases(self.cases / f"{which}.jsonl")

    def note(self, stage: str, text: str) -> None:
        self.tree["log"].append({"stage": stage, "what": text})
        print(f"[{stage}] {text}", flush=True)

    def commit(self, message: str) -> None:
        """Record the stage in git, if this folder is a repository."""
        self.save()
        if self.practice or shutil.which("git") is None:
            return

        def git(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True)

        if git("rev-parse", "--is-inside-work-tree").returncode != 0:
            return
        (self.root / "tree.html").write_text(tree_html(self.tree), encoding="utf-8",
                                             newline="\n")
        tracked = ("prompts", "cases", "tree.json", "tree.html")
        git("add", "--", *tracked)
        if git("diff", "--cached", "--quiet", "--", *tracked).returncode != 0:
            done = git("commit", "-m", message, "--", *tracked)
            if done.returncode != 0:
                print(f"  (git did not commit: {done.stderr.strip().splitlines()[-1:]})")

    # ----------------------------------------------------------- models ---

    def ask(self, model: str, prompt: str, case: dict) -> dict:
        """One reply from `model`, given `prompt` as its system prompt."""
        if model == "stub":
            return {"reply": task.stub(case), "tokens": 0, "seconds": 0.0, "cost": 0.0}
        return claude(model, prompt, task.message(case))

    def run(self, name: str, cases: list[dict], *, model: str, passes: int = 1) -> dict:
        """Score a prompt on cases. Returns {case id: share of passes it got right}.

        Replies are kept, so a case is only sent to the model once per pass.
        """
        prompt = self.prompt(name)
        jobs = []
        for case in cases:
            for number in range(passes):
                identity = json.dumps([prompt, model, case["id"], case["input"], number])
                key = hashlib.sha256(identity.encode()).hexdigest()[:24]
                if key not in self.cache:
                    jobs.append((key, case))
        if jobs:
            with ThreadPoolExecutor(8) as pool:
                answers = list(pool.map(lambda job: self.ask(model, prompt, job[1]), jobs))
            failed = [a for a in answers if a.get("error")]
            if len(failed) > len(jobs) / 5:
                raise NurseryError(f"{len(failed)} of {len(jobs)} calls to {model} failed. "
                                   f"The first said: {failed[0]['error']}")
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8", newline="\n") as out:
                for (key, case), answer in zip(jobs, answers):
                    row = {"key": key, "case": case["id"], "model": model, **answer,
                           **task.grade(case, answer["reply"])}
                    self.cache[key] = row
                    if not answer.get("error"):  # a failed call is tried again next time
                        out.write(json.dumps(row) + "\n")
        scores, rows = {}, []
        for case in cases:
            got = []
            for number in range(passes):
                identity = json.dumps([prompt, model, case["id"], case["input"], number])
                got.append(self.cache[hashlib.sha256(identity.encode()).hexdigest()[:24]])
            scores[case["id"]] = sum(row["right"] for row in got) / passes
            rows.extend(got)
        return {"scores": scores, "rows": rows, "new_calls": len(jobs)}

    def score(self, name: str, which: str, *, stage: str, model: str | None = None,
              passes: int = 1, cases: list[dict] | None = None) -> dict:
        """Score a prompt on a set of cases and log the attempt to MLflow."""
        model = model or self.agent
        cases = self.read(which) if cases is None else cases
        if not cases:
            raise NurseryError(f"cases/{which}.jsonl has no cases.")
        result = self.run(name, cases, model=model, passes=passes)
        right = sum(result["scores"].values())
        result.update(right=right, of=len(cases), share=right / len(cases))
        entry = self.tree["prompts"].get(name, {})
        with mlflow.start_run(run_name=f"{name} {stage} on {which} ({model})") as run:
            mlflow.set_tags({"nursery.prompt": name, "nursery.stage": stage,
                             "nursery.parent": entry.get("parent") or "",
                             "nursery.practice": str(self.practice).lower()})
            mlflow.log_params({"prompt": name, "parent": entry.get("parent") or "",
                               "stage": stage, "cases": which, "model": model,
                               "passes": passes, "idea": (entry.get("idea") or "")[:240],
                               "prompt_sha": hashlib.sha256(
                                   self.prompt(name).encode()).hexdigest()[:12]})
            rows = result["rows"]
            mlflow.log_metrics({
                "right": right, "cases": len(cases), "share_right": right / len(cases),
                "unreadable": sum(not row["readable"] for row in rows) / len(rows),
                "output_tokens_per_case": sum(row["tokens"] for row in rows) / len(rows),
                "seconds_per_case": sum(row["seconds"] for row in rows) / len(rows),
                "cost_reported_usd": sum(row["cost"] for row in rows),
                "new_model_calls": result["new_calls"],
            })
            mlflow.log_text(self.prompt(name), "prompt.md")
            mlflow.log_table({
                "case": [row["case"] for row in rows],
                "right": [row["right"] for row in rows],
                "answer": [json.dumps(row.get("answer")) for row in rows],
                "reply": [row["reply"][-1500:] for row in rows],
            }, "replies.json")
        result["run"] = run.info.run_id
        print(f"  {name} on {which} with {model}: {right:g}/{len(cases)}", flush=True)
        return result

    # ----------------------------------------------------------- stages ---

    def evals(self) -> bool:
        """Can the training cases tell a stub, the agent's model and a stronger one apart?"""
        self.seed()
        stub = self.score("v0", "train", stage="evals", model="stub")
        small = self.score("v0", "train", stage="evals", model=self.agent)
        strong = self.score("v0", "train", stage="evals", model=self.stronger)
        gaps = (sure_better(small["scores"], stub["scores"]),
                sure_better(strong["scores"], small["scores"]))
        passed = min(gaps) >= 0.95
        self.tree["evals"] = {
            "passed": passed,
            "stub": [stub["right"], stub["of"]], "agent": [small["right"], small["of"]],
            "stronger": [strong["right"], strong["of"]],
            "models": {"agent": self.agent, "stronger": self.stronger},
        }
        told = (f"stub {stub['right']:g}, {self.agent} {small['right']:g}, "
                f"{self.stronger} {strong['right']:g} of {stub['of']}")
        if passed:
            self.note("evals", f"The cases tell the three apart: {told}.")
        elif small["share"] > 0.9:
            self.note("evals", f"Not yet: {told}. The agent's model already gets nearly every "
                               "case right with the seed prompt, so these cases cannot show a "
                               "prompt getting better. Make them harder, or grow the prompt "
                               "for a smaller model.")
        else:
            self.note("evals", f"Not yet: {told}. The cases do not put the three in order. "
                               "Fix the cases before tuning anything.")
        self.commit("Evals check: " + ("passed" if passed else "not yet"))
        return passed

    def seed(self) -> None:
        if "v0" in self.tree["prompts"]:
            return
        if not (self.prompts / "v0.md").exists():
            raise NurseryError("Write your first prompt in prompts/v0.md.")
        self.tree["prompts"]["v0"] = {"parent": None, "idea": "the weak first prompt",
                                      "status": "kept", "why": "the seed", "generation": 0}
        self.tree["leader"] = "v0"
        result = self.score("v0", "train", stage="seed")
        self.tree["prompts"]["v0"]["train"] = [result["right"], result["of"]]
        self.note("seed", f"v0 gets {result['right']:g} of {result['of']} training cases.")
        self.commit("Seed: v0")

    def sprout(self, count: int = 4) -> list[str]:
        """Ask the gardener for variants of the current best prompt."""
        self.seed()
        parent = self.tree["leader"]
        cases = self.read("train")
        result = self.run(parent, cases, model=self.agent)
        failures = [case for case in cases if result["scores"][case["id"]] < 1]
        tried = [f"- {entry['idea']} ({entry['status']}: {entry['why']})"
                 for entry in self.tree["prompts"].values() if entry["parent"]]
        generation = 1 + max(entry["generation"] for entry in self.tree["prompts"].values())
        if self.gardener == "stub":
            written = [(f"practice variant {n + 1}",
                        f"{self.prompt(parent)}\n\n(Practice variant {n + 1}. No model wrote "
                        "this, and the stub ignores it.)") for n in range(count)]
        else:
            shown = random.Random(generation).sample(failures, min(4, len(failures)))
            written = variants(self, parent, shown, len(failures), len(cases), tried, count)
        names = []
        for idea, text in written[:count]:
            name = f"v{len(self.tree['prompts'])}"
            (self.prompts / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8",
                                                     newline="\n")
            self.tree["prompts"][name] = {"parent": parent, "idea": idea, "status": "sprout",
                                          "why": "not scored yet", "generation": generation}
            names.append(name)
        self.note("sprout", f"{', '.join(names) or 'nothing'} from {parent}.")
        self.commit(f"Sprout: {', '.join(names)} from {parent}")
        return names

    def prune(self) -> str:
        """Score the sprouts. Keep the best one if it clearly beats its parent."""
        sprouts = [n for n, e in self.tree["prompts"].items() if e["status"] == "sprout"]
        if not sprouts:
            raise NurseryError("Nothing to prune. Run `python nursery.py sprout` first.")
        parent = self.tree["leader"]
        base = self.score(parent, "train", stage="prune")
        results = {name: self.score(name, "train", stage="prune") for name in sprouts}
        best = max(sprouts, key=lambda name: results[name]["right"])
        sure = sure_better(results[best]["scores"], base["scores"])
        if 0.6 <= sure < SURE:  # promising but it could be luck: look twice
            base = self.score(parent, "train", stage="prune, second look", passes=2)
            results[best] = self.score(best, "train", stage="prune, second look", passes=2)
            sure = sure_better(results[best]["scores"], base["scores"])
        for name in sprouts:
            entry, got = self.tree["prompts"][name], results[name]
            entry["train"] = [got["right"], got["of"]]  # as it stood when it was pruned
            entry["run"] = got["run"]
            versus = f"{got['right']:g} against {parent}'s {base['right']:g} of {got['of']}"
            if name == best and sure >= SURE:
                entry.update(status="kept", why=f"clearly better than {parent}: {versus}")
            elif got["right"] <= base["right"]:
                entry.update(status="dropped", why=f"no better than {parent}: {versus}")
            elif sure >= SURE:
                entry.update(status="dropped", why=f"{best} did better: {got['right']:g} "
                                                   f"against {results[best]['right']:g}")
            else:
                entry.update(status="dropped",
                             why=f"ahead of {parent}, but it could be luck: {versus}")
        if self.tree["prompts"][best]["status"] == "kept":
            self.tree["leader"] = best
        kept = self.tree["leader"]
        self.note("prune", f"kept {kept}" if kept != parent else
                  f"no variant clearly beat {parent}, which stays")
        self.commit(f"Prune: {'keep ' + kept if kept != parent else 'nothing beat ' + parent}")
        return kept

    def harden(self) -> None:
        """Test the best prompt on unseen cases; its failures become training cases."""
        leader = self.tree["leader"]
        entries = self.tree["prompts"]
        unseen = self.read("unseen")
        if not unseen:
            raise NurseryError("cases/unseen.jsonl is empty. Add cases the prompts have "
                               "never been scored on (`python desk.py --unseen 30`).")
        # Whoever the leader has to beat: the last prompt that survived unseen cases.
        proven = leader
        while proven != "v0" and entries[proven]["status"] != "hardened":
            proven = entries[proven]["parent"]
        got = self.score(leader, "unseen", stage="harden")
        entries[leader].setdefault("unseen", []).append([got["right"], got["of"]])
        if proven != leader:
            base = self.score(proven, "unseen", stage="harden")
            entries[proven].setdefault("unseen", []).append([base["right"], base["of"]])
            versus = (f"{got['right']:g} against {proven}'s {base['right']:g} of {got['of']} "
                      "unseen cases")
            if sure_better(got["scores"], base["scores"]) >= SURE:
                entries[leader].update(status="hardened", why=f"held up: {versus}")
                self.note("harden", f"{leader} held up: {versus}.")
            else:
                step = leader
                while step != proven:
                    entries[step].update(
                        status="dropped",
                        why=f"won in training but did not hold up: {versus}"
                        if step == leader else "its line did not hold up on unseen cases")
                    step = entries[step]["parent"]
                self.tree["leader"] = proven
                self.note("harden", f"{leader} did not hold up: {versus}. Back to {proven}.")
                got = base
        else:
            self.note("harden", f"{leader} gets {got['right']:g} of {got['of']} unseen cases.")
        # Real failures go back in as training cases; the rest of the batch is spent.
        # They get a new id, so every prompt is asked afresh: the one that failed a case
        # once would otherwise carry that failure into every later comparison.
        failed = [dict(case, id=f"{case['id']}-again",
                       came_from=f"{self.tree['leader']} failed it when unseen")
                  for case in unseen if got["scores"][case["id"]] < 1]
        passed = [case for case in unseen if got["scores"][case["id"]] == 1]
        task.write_cases(self.cases / "train.jsonl", self.read("train") + failed)
        task.write_cases(self.cases / "spent.jsonl", self.read("spent") + passed)
        task.write_cases(self.cases / "unseen.jsonl", [])
        self.note("harden", f"{len(failed)} failed cases moved into the training cases, "
                            f"{len(passed)} set aside as spent.")
        self.commit(f"Harden: {self.tree['leader']}, {len(failed)} failures become training cases")

    def grow(self, rounds: int, generations: int, count: int, unseen: int) -> None:
        if not self.practice and not self.tree.get("evals", {}).get("passed"):
            raise NurseryError("Check the evals first: `python nursery.py evals`. Tuning "
                               "against cases that cannot tell models apart proves nothing.")
        self.seed()
        for number in range(rounds):
            for _ in range(generations):
                self.sprout(count)
                self.prune()
            self.harden()
            if number + 1 < rounds:
                if not hasattr(task, "fresh_unseen"):
                    print("Add fresh cases to cases/unseen.jsonl for the next round.")
                    break
                task.fresh_unseen(self.cases, unseen)
                self.commit("Fresh unseen cases")
        self.note("graduate", f"{self.tree['leader']} is ready for your sign-off: "
                              "`python nursery.py graduate`.")
        self.save()

    def graduate(self) -> None:
        leader = self.tree["leader"]
        if not leader:
            raise NurseryError("There is nothing to graduate yet.")
        self.tree["prompts"][leader]["status"] = "graduated"
        self.tree["graduated"] = leader
        shutil.copyfile(self.prompts / f"{leader}.md", self.prompts / "graduated.md")
        self.note("graduate", f"{leader} graduated. It is in prompts/graduated.md.")
        self.commit(f"Graduate: {leader}")


# ------------------------------------------------------------ the models ---


def claude(model: str, prompt: str, text: str, *, tries: int = 3) -> dict:
    """One reply from Claude Code, headless, with no tools and no project settings."""
    name, _, option = model.partition("/")
    with tempfile.TemporaryDirectory(prefix="nursery-") as empty:
        (Path(empty) / "prompt.md").write_text(prompt, encoding="utf-8")
        command = ["claude", "-p", "--model", name, "--tools", "",
                   "--system-prompt-file", str(Path(empty) / "prompt.md"),
                   "--output-format", "json", "--no-session-persistence",
                   "--strict-mcp-config", "--setting-sources", ""]
        if option == "no-thinking":
            command += ["--settings", '{"alwaysThinkingEnabled": false}']
        problem = "no reply"
        for attempt in range(tries):
            started = time.monotonic()
            try:
                done = subprocess.run(command, input=text, capture_output=True, text=True,
                                      encoding="utf-8", timeout=600, cwd=empty)
            except FileNotFoundError:
                raise NurseryError("Real runs need Claude Code (the `claude` command), signed "
                                   "in. `python nursery.py` on its own is a practice run "
                                   "that needs no model.") from None
            except subprocess.TimeoutExpired:
                problem = "timed out"
                continue
            line = next((l for l in done.stdout.splitlines() if l.startswith("{")), "")
            try:
                told = json.loads(line)
            except ValueError:
                problem = (done.stderr or done.stdout).strip()[-300:] or "no reply"
                time.sleep(5 * (attempt + 1))
                continue
            if told.get("is_error"):
                problem = str(told.get("result"))[:300]
                time.sleep(5 * (attempt + 1))
                continue
            return {"reply": told.get("result") or "", "cost": told.get("total_cost_usd") or 0.0,
                    "tokens": (told.get("usage") or {}).get("output_tokens", 0),
                    "seconds": time.monotonic() - started}
    return {"reply": "", "tokens": 0, "seconds": 0.0, "cost": 0.0, "error": problem}


BRIEF = """\
You improve the instructions (system prompt) of an AI agent. The agent runs on a small,
fast model that does not think before it answers: whatever working it needs, it has to
write in its reply.

THE AGENT'S CURRENT PROMPT ({parent}), which gets {right} of {of} test cases right:
<prompt>
{prompt}
</prompt>

EARLIER IDEAS AND HOW THEY DID:
{tried}

{shown} OF THE {failed} CASES IT GETS WRONG. Each shows what the agent was given, the end
of what it replied, and the right answer.
{failures}

Write {count} new versions of the prompt. Each must try a different idea for fixing the
kinds of mistake you see, and must be a complete prompt that replaces the current one.
Write general instructions: do not copy these cases or their answers into a prompt.
Do not repeat an idea that was dropped unless you change it.

Use exactly this layout for each version, and nothing outside it:

=== VERSION ===
IDEA: one short line saying what is different
PROMPT:
the full prompt
=== END ===
"""


def variants(garden: Garden, parent: str, shown: list[dict], failed: int, of: int,
             tried: list[str], count: int) -> list[tuple[str, str]]:
    """Ask the gardener model for new versions of a prompt. Returns (idea, prompt) pairs."""
    prompt = garden.prompt(parent)
    blocks = []
    for case in shown:
        reply = garden.run(parent, [case], model=garden.agent)["rows"][0]["reply"]
        blocks.append(f"<case>\n<given>\n{task.message(case)}</given>\n"
                      f"<agent_replied>\n...{reply[-1800:]}\n</agent_replied>\n"
                      f"<right_answer>{json.dumps(case['expected'])}</right_answer>\n</case>")
    brief = BRIEF.format(parent=parent, right=of - failed, of=of, prompt=prompt,
                         tried="\n".join(tried) or "(none yet)", shown=len(shown),
                         failed=failed, failures="\n".join(blocks), count=count)
    answer = claude(garden.gardener, "You are an expert at writing prompts for AI agents.",
                    brief)
    if answer.get("error"):
        raise NurseryError(f"The gardener ({garden.gardener}) did not answer: {answer['error']}")
    found = re.findall(r"=== VERSION ===\s*IDEA:(.*?)\nPROMPT:\n(.*?)\n=== END ===",
                       answer["reply"], flags=re.S)
    with mlflow.start_run(run_name=f"sprout from {parent} ({garden.gardener})"):
        mlflow.set_tags({"nursery.stage": "sprout", "nursery.parent": parent})
        mlflow.log_params({"stage": "sprout", "parent": parent, "model": garden.gardener})
        mlflow.log_metrics({"variants": len(found), "cost_reported_usd": answer["cost"]})
        mlflow.log_text(brief, "brief.md")
        mlflow.log_text(answer["reply"], "gardener_reply.md")
    if not found:
        raise NurseryError("The gardener's reply had no versions in the layout asked for. "
                           "It is in MLflow as gardener_reply.md.")
    return [(idea.strip(), text.strip()) for idea, text in found]


def sure_better(ours: dict, theirs: dict, resamples: int = 4000) -> float:
    """How often `ours` beats `theirs` when the shared cases are drawn again at random.

    Both are {case id: share right}. 0.5 means no difference; near 1 means the
    lead is very unlikely to be luck in which cases happened to be picked.
    """
    shared = sorted(set(ours) & set(theirs))
    if not shared:
        return 0.5
    gaps = [ours[case] - theirs[case] for case in shared]
    rng = random.Random(0)
    wins = 0.0
    for _ in range(resamples):
        total = sum(rng.choice(gaps) for _ in gaps)
        wins += 1 if total > 0 else 0.5 if total == 0 else 0
    return wins / resamples


# --------------------------------------------------------------- the tree ---

COLOURS = {"kept": "#2f7d4f", "hardened": "#1f5f8b", "graduated": "#7a4fa3",
           "dropped": "#9a9a9a", "sprout": "#b8860b"}


def tree_lines(tree: dict) -> list[str]:
    """The family tree as indented text."""
    lines = []

    def walk(name: str, indent: str, last: bool, top: bool) -> None:
        entry = tree["prompts"][name]
        score = "{:g}/{}".format(*entry["train"]) if entry.get("train") else "-"
        unseen = "".join("  unseen {:g}/{}".format(*u) for u in entry.get("unseen", []))
        branch = "" if top else ("└─ " if last else "├─ ")
        lines.append(f"{indent}{branch}{name}  {entry['status']:<9} {score:<7} "
                     f"{entry['idea']}{unseen}")
        if entry["parent"]:
            lines.append(f"{indent}{'' if top else ('   ' if last else '│  ')}      "
                         f"{entry['why']}")
        children = [n for n, e in tree["prompts"].items() if e["parent"] == name]
        for number, child in enumerate(children):
            walk(child, indent + ("" if top else ("   " if last else "│  ")),
                 number == len(children) - 1, False)

    if "v0" in tree["prompts"]:
        walk("v0", "", True, True)
    return lines


def tree_html(tree: dict) -> str:
    """The family tree as one self-contained page."""
    cards = []

    def walk(name: str) -> str:
        entry = tree["prompts"][name]
        colour = COLOURS.get(entry["status"], "#444")
        score = "{:g} of {}".format(*entry["train"]) if entry.get("train") else "not scored"
        unseen = "".join("<br>unseen: {:g} of {}".format(*u) for u in entry.get("unseen", []))
        children = "".join(walk(n) for n, e in tree["prompts"].items() if e["parent"] == name)
        return (f'<li><div class="card" style="border-color:{colour}">'
                f'<b>{name}</b> <span style="color:{colour}">{entry["status"]}</span>'
                f'<div class="score">{score}{unseen}</div>'
                f'<div>{html.escape(entry["idea"])}</div>'
                f'<div class="why">{html.escape(entry["why"])}</div></div>'
                + (f"<ul>{children}</ul>" if children else "") + "</li>")

    if "v0" in tree["prompts"]:
        cards.append(f"<ul class='tree'>{walk('v0')}</ul>")
    log = "".join(f"<li><b>{html.escape(e['stage'])}</b> {html.escape(e['what'])}</li>"
                  for e in tree["log"])
    return (PAGE.replace("<!--tree-->", "".join(cards))
            .replace("<!--log-->", log))


PAGE = """<!doctype html><meta charset="utf-8"><title>Prompt family tree</title>
<style>
body { font: 15px/1.45 system-ui, sans-serif; margin: 2rem; color: #222; background: #fafaf7 }
ul.tree, ul.tree ul { list-style: none; margin: 0; padding-left: 1.6rem;
  border-left: 2px solid #ddd }
ul.tree { border: 0; padding: 0 }
li { margin: .6rem 0 }
.card { border-left: 6px solid; background: #fff; padding: .5rem .8rem; max-width: 44rem;
  border-radius: 4px; box-shadow: 0 1px 2px #0002 }
.score { float: right; text-align: right; font-variant-numeric: tabular-nums; margin-left: 1rem }
.why { color: #666; font-size: 13px }
ol { color: #444 }
</style>
<h1>Prompt family tree</h1>
<p>Scores are training cases right, at the time each prompt was pruned.</p>
<!--tree-->
<h2>What happened</h2><ol><!--log--></ol>
"""


# ------------------------------------------------------------ command line ---


def practice() -> None:
    """Every stage with a stub in place of the models, in a scratch copy of this folder."""
    here = Path(__file__).resolve().parent
    mlflow.set_experiment(EXPERIMENT + "-practice")
    with tempfile.TemporaryDirectory(prefix="nursery-practice-",
                                     ignore_cleanup_errors=True) as scratch:
        root = Path(scratch) / "nursery"
        shutil.copytree(here / "prompts", root / "prompts")
        (root / "cases").mkdir()
        keep = 6 if QUICK else None
        for which in ("train", "unseen"):
            task.write_cases(root / "cases" / f"{which}.jsonl",
                             task.read_cases(here / "cases" / f"{which}.jsonl")[:keep])
        for leftover in root.glob("prompts/v[1-9]*.md"):
            leftover.unlink()
        garden = Garden(root, practice=True)
        garden.grow(rounds=1, generations=1, count=2, unseen=0)
        print()
        print("\n".join(tree_lines(garden.tree)))
    print("\nThat was a practice run. A stub answered in place of every model, so nothing "
          "improved and\nnothing in this folder changed. For a real run: "
          "`python nursery.py evals`, then `python nursery.py grow`.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("evals", help="check the cases can tell models apart")
    commands.add_parser("seed", help="score the first prompt")
    sprout = commands.add_parser("sprout", help="write variants of the best prompt")
    commands.add_parser("prune", help="score the variants and keep a clear winner")
    commands.add_parser("harden", help="test the best prompt on unseen cases")
    grow = commands.add_parser("grow", help="seed, then rounds of sprout, prune and harden")
    grow.add_argument("--rounds", type=int, default=2, help="how many times to harden")
    grow.add_argument("--generations", type=int, default=2,
                      help="sprout and prune this many times before each harden")
    grow.add_argument("--unseen", type=int, default=30,
                      help="fresh unseen cases to make between rounds")
    for command in (sprout, grow):
        command.add_argument("-n", "--variants", type=int, default=4)
    commands.add_parser("tree", help="print the family tree and write tree.html")
    commands.add_parser("graduate", help="sign off the best prompt")
    args = parser.parse_args()

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        sys.exit("nursery: MLFLOW_TRACKING_URI is not set. Run this from a JupyterLab terminal "
                 "of `uv run gradflo start`,\nor set it to the MLflow address that command "
                 "prints.")
    try:
        if args.command is None:
            practice()
            return
        mlflow.set_experiment(EXPERIMENT)
        garden = Garden(Path(__file__).resolve().parent)
        if args.command == "evals":
            garden.evals()
        elif args.command == "seed":
            garden.seed()
        elif args.command == "sprout":
            garden.sprout(args.variants)
        elif args.command == "prune":
            garden.prune()
        elif args.command == "harden":
            garden.harden()
        elif args.command == "grow":
            garden.grow(args.rounds, args.generations, args.variants, args.unseen)
        elif args.command == "graduate":
            garden.graduate()
        print()
        print("\n".join(tree_lines(garden.tree)))
        (garden.root / "tree.html").write_text(tree_html(garden.tree), encoding="utf-8",
                                               newline="\n")
        garden.save()
        print("\nThe same tree as a page: tree.html")
    except NurseryError as problem:
        sys.exit(f"nursery: {problem}")


if __name__ == "__main__":
    main()
