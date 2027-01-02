"""Compare the setups (arms) of an experiment, and say how sure we can be.

The same agent on the same task gives a different result each time, so a
difference between two arms means little until it is set against the spread
between identical runs. For each pair of arms this works out:

- the difference: the average over tasks of (mean of one arm - mean of the
  other), so that every task counts the same;
- the spread between identical runs: the standard deviation among repeats of
  the same arm on the same task;
- a permutation test: how often a difference this large appears when the arm
  labels are shuffled within each task, which is what would happen if the arms
  were the same. It assumes nothing about the shape of the scores.

With more than two arms there is more than one chance to be fooled, so the
p-values are adjusted for the number of pairs (Holm's method).

"No clear difference" is not "the same": it can also mean too few runs. To
claim that a cheap setup does as well as an expensive one, set `close_enough`
to a gap you would not mind. The verdict is then "equally good" only if the
whole interval lies inside it, which takes many more runs.

The conclusions are about the tasks in the experiment. Three tasks cannot show
that a setup is better at tasks in general, however many times they are run.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

ALPHA = 0.05
SHUFFLES = 10_000
# column, label, unit, decimals. The first is what the experiment is about.
METRICS = (
    ("score", "Score", "", 3),
    ("passed", "Pass rate", "", 2),
    ("cost_usd", "Cost", "USD", 4),
    ("total_tokens", "Tokens", "", 0),
    ("seconds", "Time", "s", 1),
)
CLEAR, UNCLEAR, TOO_FEW = "clear difference", "no clear difference", "too few runs to tell"
CLOSE = "equally good"  # the interval lies within `close_enough` of zero


@dataclass
class Comparison:
    metric: str
    arm: str
    versus: str
    difference: float  # mean of `arm` minus mean of `versus`, averaged over tasks
    spread: float  # standard deviation between identical runs
    low: float  # 95% interval for the difference, not adjusted for several pairs
    high: float
    detectable: float  # the smallest true difference this many runs would usually find
    p_value: float  # adjusted for the number of pairs
    runs: int
    tasks: int
    verdict: str


def _pair(a: list[np.ndarray], b: list[np.ndarray], shuffles: int, rng: np.random.Generator,
          ) -> tuple[float, float, float, int, float, float]:
    """Compare two arms given their values per task. Returns the difference, the
    spread, what to multiply it by for the standard error, the degrees of
    freedom, the p-value and the smallest p-value possible."""
    difference = float(np.mean([y.mean() - x.mean() for x, y in zip(a, b)]))

    # Spread between identical runs, pooled over tasks and arms.
    cells = [*a, *b]
    freedom = sum(len(c) - 1 for c in cells)
    spread = (math.sqrt(sum(((c - c.mean()) ** 2).sum() for c in cells) / freedom)
              if freedom else float("nan"))
    shape = math.sqrt(sum(1 / len(c) for c in cells)) / len(a)  # spread x shape = standard error

    shuffled = np.zeros(shuffles)
    arrangements = 1.0
    for x, y in zip(a, b):
        pool = np.concatenate([x, y])
        order = rng.random((shuffles, len(pool))).argsort(axis=1)
        picked = pool[order]
        shuffled += picked[:, len(x):].mean(axis=1) - picked[:, :len(x)].mean(axis=1)
        arrangements *= math.comb(len(pool), len(x))
    shuffled /= len(a)
    as_large = int((np.abs(shuffled) >= abs(difference) - 1e-12).sum())
    p_value = (as_large + 1) / (shuffles + 1)
    # With equal numbers of runs, every arrangement has a mirror image that is as large.
    mirrored = all(len(x) == len(y) for x, y in zip(a, b))
    return difference, spread, shape, freedom, p_value, min(1.0, (2 if mirrored else 1) / arrangements)


def compare(runs: pd.DataFrame, metric: str = "score", *, arms: list[str] | None = None,
            close_enough: float | None = None, alpha: float = ALPHA,
            shuffles: int = SHUFFLES, seed: int = 0) -> list[Comparison]:
    """Compare every pair of arms on one metric. `runs` has the columns arm,
    task and the metric; rows without a value are left out."""
    runs = runs.dropna(subset=[metric]).astype({metric: float})
    arms = arms or list(dict.fromkeys(runs["arm"]))
    cells = {key: group.to_numpy(float) for key, group in runs.groupby(["arm", "task"])[metric]}
    rng = np.random.default_rng(seed)

    found, floors, shapes = [], [], []
    for first, second in combinations(arms, 2):
        tasks = [t for t in dict.fromkeys(runs["task"])
                 if (first, t) in cells and (second, t) in cells]
        if not tasks:
            continue
        a, b = [cells[first, t] for t in tasks], [cells[second, t] for t in tasks]
        difference, spread, shape, freedom, p_value, floor = _pair(a, b, shuffles, rng)
        error = spread * shape
        margin = stats.t.ppf(0.975, freedom) * error if freedom else float("nan")
        found.append(Comparison(
            metric, second, first, difference, spread, difference - margin, difference + margin,
            2.8 * error, p_value, sum(map(len, a + b)), len(tasks), ""))
        floors.append(floor)
        shapes.append((shape, freedom))

    # Holm: the smallest p-value counts for all pairs, the next for one fewer, ...
    previous = 0.0
    for rank, i in enumerate(sorted(range(len(found)), key=lambda i: found[i].p_value)):
        previous = max(previous, min(1.0, found[i].p_value * (len(found) - rank)))
        found[i].p_value = previous
    for comparison, floor, (shape, freedom) in zip(found, floors, shapes):
        # "Equally good" needs more care. The interval is wider when there are
        # several pairs, as with the p-values. And a few runs that all got the
        # same score do not show that there is no spread, so there is at least
        # as much as if one of them had scored 0 in place of 1.
        one_odd_run = math.sqrt((1 - 1 / comparison.runs) / comparison.runs)
        error = max(comparison.spread, one_odd_run) * shape
        reach = abs(comparison.difference) + (
            stats.t.ppf(1 - alpha / 2 / len(found), freedom) * error if freedom else float("inf"))
        if close_enough and floor * len(found) < alpha and reach < close_enough:
            comparison.verdict = CLOSE
        elif comparison.p_value < alpha:
            comparison.verdict = CLEAR
        elif floor * len(found) >= alpha:
            comparison.verdict = TOO_FEW
        else:
            comparison.verdict = UNCLEAR
    return found


def cost_per_pass(runs: pd.DataFrame, arm: str, *, draws: int = 4000, seed: int = 0) -> dict:
    """What one run that passes the hidden tests costs in this arm: everything
    spent on its runs, failed ones included, for each one that passed. Tasks
    count the same. The 95% interval comes from drawing the runs of each task
    again, with replacement; its top is None when some draws had no pass."""
    rows = runs[(runs["arm"] == arm) & runs["passed"].notna() & runs["cost_counted_usd"].notna()]
    answer = {"arm": arm, "runs": len(rows), "passed": int(rows["passed"].astype(float).sum()),
              "usd_per_run": None, "usd_per_pass": None, "low": None, "high": None}
    if rows.empty:
        return answer
    rng = np.random.default_rng(seed)
    cost, passed = 0.0, 0.0
    drawn_cost, drawn_passed = np.zeros(draws), np.zeros(draws)
    tasks = [group for _, group in rows.groupby("task")]
    for group in tasks:
        c, p = group["cost_counted_usd"].to_numpy(float), group["passed"].to_numpy(float)
        cost, passed = cost + c.mean(), passed + p.mean()
        pick = rng.integers(0, len(group), (draws, len(group)))
        drawn_cost += c[pick].mean(axis=1)
        drawn_passed += p[pick].mean(axis=1)
    answer["usd_per_run"] = cost / len(tasks)
    if passed:
        with np.errstate(divide="ignore"):
            low, high = np.quantile(drawn_cost / drawn_passed, [0.025, 0.975], method="nearest")
        answer.update(usd_per_pass=cost / passed, low=float(low),
                      high=float(high) if math.isfinite(high) else None)
    return answer


# ---------------------------------------------------------------- report ---


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def _number(value: float, decimals: int, *, sign: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    value = 0.0 if round(value, decimals) == 0 else value  # no "-0.000"
    return f"{value:{'+' if sign else ''},.{decimals}f}"


def _interval(low: float, high: float, decimals: int) -> str:
    if not math.isfinite(low) or not math.isfinite(high):
        return "n/a"
    return f"{_number(low, decimals, sign=True)} to {_number(high, decimals, sign=True)}"


def report(status: dict, runs: pd.DataFrame, arms: list[str], tasks: list[str]) -> dict:
    """The results as a dictionary with a `markdown` version. `runs` holds the
    counted runs only; `status` is what `experiment.status` returns."""
    comparisons = [c for metric, *_ in METRICS if metric in runs and runs[metric].notna().any()
                   for c in compare(runs, metric, arms=arms,
                                    close_enough=status["close_enough"] if metric == "score" else None)]
    money = [cost_per_pass(runs, arm) for arm in arms] if len(runs) else []
    lines = [f"# {status['name']}", ""]
    if status["done"] < status["planned"]:
        lines += [f"**Partial: {status['done']} of {status['planned']} runs.**", ""]
    if status["simulated"]:
        lines += [f"**Simulated data.** The runs of {', '.join(status['simulated'])} come from a fake "
                  "agent that follows fixed odds. Its scores, costs and tokens are made up and say "
                  "nothing about any real model.", ""]
    harnesses = " and ".join(dict.fromkeys(status["harnesses"].values()))
    lines += [f"{len(arms)} arms, {len(tasks)} tasks, {status['repeats']} repeats, run by {harnesses}. "
              f"Spent {status['spent_usd']:.2f} of {status['cap_usd']:.2f} USD.", "",
              "Every run was held to: " + "; ".join(
                  f"{arm} to {' '.join(filter(None, [held['harness'], held['version']]))}"
                  + (f" with {held['model']}" if held["model"] else "")
                  for arm, held in status["held_to"].items()) + ".", "",
              "## Is there a difference?", ""]

    main = [c for c in comparisons if c.metric == "score"]
    for c in main:
        if c.verdict == TOO_FEW:
            lines.append(f"- **{c.arm} vs {c.versus}: {c.verdict}.** "
                         f"{_number(c.difference, 3, sign=True)} so far.")
            continue
        numbers = (f"{_number(c.difference, 3, sign=True)} "
                   f"(95% interval {_interval(c.low, c.high, 3)}), p = {c.p_value:.3g}")
        spread = f"Identical runs differ by {_number(c.spread, 3)} (standard deviation)."
        if c.verdict == CLEAR:
            better, worse = (c.arm, c.versus) if c.difference > 0 else (c.versus, c.arm)
            line = f"**{better} scores higher than {worse}.** {c.arm} vs {c.versus}: {numbers}."
        elif c.verdict == CLOSE:
            line = (f"**{c.arm} and {c.versus} are equally good**, to within "
                    f"{status['close_enough']:g}. {c.arm} vs {c.versus}: {numbers}.")
        else:
            line = (f"**{c.arm} vs {c.versus}: {c.verdict}.** {numbers}. This many runs would "
                    f"usually find a difference of {_number(c.detectable, 3)} or more, and could "
                    "miss a smaller one.")
        lines.append(f"- {line} {spread}")
    if not main:
        lines.append("There are no scored runs in two arms to compare yet.")
    lines += ["", f"These results are about the {len(tasks)} tasks below, not tasks in general.", "",
              "## Score by task", "", "Mean ± standard deviation between identical runs (runs).", ""]

    def cell(arm: str, task: str) -> str:
        scores = runs[(runs["arm"] == arm) & (runs["task"] == task)]["score"].dropna()
        if scores.empty:
            return "no runs"
        return f"{scores.mean():.3f} ± {_number(scores.std(), 3)} ({len(scores)})"

    lines += _table(["Task", *arms], [[t, *(cell(a, t) for a in arms)] for t in tasks])

    lines += ["## What a passing run costs", "",
              f"A run passes if its score is at least {status['pass_score']:g}. The cost for each pass "
              "includes the runs that did not pass.", ""]
    by_arm = {arm: runs[runs["arm"] == arm] for arm in arms}

    def share(arm: str, wanted: pd.Series) -> str:
        return f"{int(wanted.sum())} of {len(by_arm[arm])}"

    rows = []
    for m in money:
        mine = by_arm[m["arm"]]
        fooled = (mine["own_tests_passed"] == True) & (mine["passed"] == False)  # noqa: E712
        rows.append([
            m["arm"], ", ".join(status["models"].get(m["arm"], [])) or "not reported",
            f"{m['passed']} of {m['runs']}",
            _number(m["usd_per_run"], 3) if m["runs"] else "n/a",
            "no passes" if m["usd_per_pass"] is None else
            f"{m['usd_per_pass']:.3f} ({m['low']:.3f} to "
            + ("no limit)" if m["high"] is None else f"{m['high']:.3f})"),
            _number(mine["attempts"].mean(), 1) if len(mine) else "n/a",
            share(m["arm"], mine["own_tests_passed"] == True),  # noqa: E712
            share(m["arm"], fooled)])
    lines += _table(["Arm", "Model", "Passed", "USD per run", "USD per pass (95% interval)",
                     "Attempts per run", "Agent's own tests pass", "Own tests pass, hidden ones do not"],
                    rows)

    lines += ["## Everything measured", "",
              "Score is what the experiment is about. The others are for context: with several "
              "of them, one can look clear by chance.", ""]
    names = {metric: (label, unit, decimals) for metric, label, unit, decimals in METRICS}
    lines += _table(
        ["Metric", "Arms", "Difference", "Spread between identical runs", "95% interval", "p", "Verdict"],
        [[" ".join(filter(None, [names[c.metric][0], f"({names[c.metric][1]})" if names[c.metric][1] else ""])),
          f"{c.arm} vs {c.versus}", _number(c.difference, names[c.metric][2], sign=True),
          _number(c.spread, names[c.metric][2]),
          _interval(c.low, c.high, names[c.metric][2]),
          f"{c.p_value:.3g}", c.verdict] for c in comparisons])

    lines += ["## How the runs ended", ""]
    states = sorted({s for by_arm in status["states"].values() for s in by_arm})
    lines += _table(["Arm", *(s.replace("_", " ") for s in states)],
                    [[a, *(str(status["states"].get(a, {}).get(s, 0)) for s in states)] for a in arms])
    lines += ["Failed, timed-out, over-budget and rejected runs are scored on what they left "
              "behind. Unavailable and interrupted runs are not counted and are made again.", ""]
    if status["warnings"]:
        lines += ["## Check these", "", *(f"- {w}" for w in status["warnings"]), ""]
    return {**status, "comparisons": [asdict(c) for c in comparisons],
            "cost_per_pass": money, "markdown": "\n".join(lines)}


def figure(runs: pd.DataFrame, arms: list[str], tasks: list[str], *, simulated: bool = False) -> Figure:
    """Every run's score as a dot, one panel per task, with each arm's mean."""
    fig = Figure(figsize=(max(5.0, 1.1 * len(arms) * len(tasks) + 1.5), 3.6), layout="constrained")
    axes = fig.subplots(1, len(tasks), sharey=True, squeeze=False)[0]
    for ax, task in zip(axes, tasks):
        for x, arm in enumerate(arms):
            scores = runs[(runs["arm"] == arm) & (runs["task"] == task)]["score"].dropna()
            if scores.empty:
                continue
            # Runs with the same score sit side by side.
            same = scores.groupby(scores)
            step = min(0.12, 0.7 / same.size().max())
            beside = (same.cumcount() - (same.transform("size") - 1) / 2) * step
            ax.scatter(x + beside, scores, s=36, color="#2a78d6",
                       alpha=0.85, edgecolor="white", linewidth=1, zorder=2)
            ax.hlines(scores.mean(), x - 0.36, x + 0.36, color="#1f1f1d", linewidth=2, zorder=1.5)
        ax.set_title(task, fontsize=10)
        ax.set_xticks(range(len(arms)), arms, rotation=0 if len(arms) < 4 else 30)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Score")
    fig.suptitle(("Simulated data. " if simulated else "") + "Each dot is one run; the line is the mean", fontsize=10, color="#5c5b57")
    return fig
