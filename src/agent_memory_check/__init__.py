"""memory_verdict 0.1.0: should this agent keep its memory? A replicate-aware verdict against fair controls.

From the Science of Insight case study "Where stored memory actually helps an agent" (Agent Systems,
2026-12-11). Prototype; tested only on that study's simulations.

What it does
  You ran the same tasks under several arms: the agent with memory, the agent with no memory, the agent
  replaying its recent history (and, if you like, a same-length filler). You repeated the whole evaluation R
  times; each repeat (a "replicate") has its own seed and, for the memory arm, its own warm-up set. Give the
  per-task scores (pass/fail or any number) as arrays of shape (R, n_tasks), paired by replicate and task.

  For each reference arm it averages the memory-minus-reference difference within each replicate, then puts
  a t interval on the mean of those R replicate-level differences. The verdict follows the MemVerdict rule
  (Dixit et al.): Necessary if memory beats every reference (every lower bound above 0), Burden if it loses to
  any reference (some upper bound below 0), Neutral otherwise. Requiring every lower bound to clear 0 is an
  intersection-union test, so with valid intervals a false Necessary is held at the one-sided level (2.5% at level 0.95)
  without a multiplicity correction (with few replicates and lock-in effects the intervals are not valid); a false Burden is at most the level times the number of references.

When to trust it
  * The replicate, not the task, is the unit of the interval. In the case study, when memory's effect varied
    by warm-up set, intervals that resampled only tasks, or used one run, or the best of several warm-up sets,
    called memory Necessary 11% to 75% of the time when it was no better than replay; this rule stayed near its
    nominal rate with 5 or more replicates under ordinary warm-up effects;
    when memory locks in a right or wrong rule, 5 can never get below 2.5% and at least 6 are needed.
  * Replicates are independent reruns: fresh seeds and, for memory, fresh warm-up sets.
  * If you chose this memory design out of several, pass only replicates that were not used to choose it.
    Holding out tasks from the same runs did not remove the selection bias in the case study; fresh
    replicates did.

When not to trust it
  * With 3 replicates, a memory whose warm-up set locks in a right or wrong rule can be all-lucky one time in
    eight, and the interval cannot see it (in the case study's simulation of that scenario the false Necessary
    share with 3 replicates was several times the nominal rate). The tool warns below 5 replicates and refuses
    fewer than 3.
  * Neutral is not "no effect". In the case study a real 10-point gain was called Necessary only about two
    times in three with 10 replicates and much less often with 3 or 5.
  * It says nothing about cost, latency, risk or whether the memory still works when facts change; weigh
    those separately. It was tested only on simulated pass/fail tasks with 100 to 200 tasks.

Warnings
  * Fewer than 5 replicates.
  * Replicates disagree in sign: the replicate-level differences for a reference include both signs AND their
    between-replicate standard deviation is more than `spread_ratio` (default 2) times the standard error that
    task-level noise alone would give (pooled within-replicate standard deviation of the per-task differences
    divided by the square root of the number of tasks). Both quantities are in the score's own units, so the
    check does not depend on the score scale (pass/fail, 0 to 100, seconds). With no warm-up effect the ratio
    is about 1; a sign flip from task noise alone is not flagged.
  * A no-memory or history-replay reference seems absent. Names are compared after lower-casing and removing
    everything but letters and digits: "none", "nomemory" (also "no-memory", "no_memory", "No Memory"),
    "nomem", "withoutmemory", "memoryless" and "baseline" count as no memory; any name containing "replay" or
    "history" counts as replay. Pass no_memory_ref= and replay_ref= (CLI --no-memory-ref, --replay-ref) to name
    them yourself; then no guessing is done.
  * Neutral verdicts, which with few replicates often hide real gains.

Use
  from memory_verdict import verdict, from_long
  rep = verdict({"memory": M, "none": N, "replay": H})      # each (R, n) arrays
  print(rep.summary()); rep.to_dict()

  rep = from_long(df, arm="arm", replicate="seed", task="task_id", score="passed")   # pandas or list of dicts

  python memory_verdict.py runs.csv --arm arm --replicate seed --task task_id --score passed \\
      [--memory memory] [--references none,replay,filler] [--level 0.95] \\
      [--no-memory-ref none] [--replay-ref replay]
"""
import csv
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"
TOOL = f"memory_verdict {__version__}"
NO_MEMORY_NAMES = {"none", "nomemory", "nomem", "withoutmemory", "memoryless", "baseline"}


def _norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


# ---------- t quantile without scipy ----------
def _betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta (Numerical Recipes, modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - p if t > 0 else p


def t_quantile(p, df):
    """Quantile of Student's t by bisection on the CDF (0.5 < p < 1)."""
    if not (0.5 < p < 1) or df < 1:
        raise ValueError("t_quantile needs 0.5 < p < 1 and df >= 1")
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- the verdict ----------
@dataclass
class Report:
    verdict: str
    memory: str
    replicates: int
    tasks: int
    level: float
    t_crit: float
    margin: float
    binding: str
    contrasts: dict
    means: dict
    warnings: list = field(default_factory=list)

    def summary(self):
        lines = [f"{TOOL}: verdict {self.verdict.upper()} for '{self.memory}' "
                 f"({self.replicates} replicates x {self.tasks} tasks, level {self.level})",
                 f"  margin over the strongest reference ({self.binding}): {self.margin:+.4f}"]
        for ref, c in self.contrasts.items():
            lines.append(f"  vs {ref:<10} diff {c['diff']:+.4f}  interval [{c['lo']:+.4f}, {c['hi']:+.4f}]  "
                         f"replicate range {c['replicate_min']:+.4f} to {c['replicate_max']:+.4f}")
        lines.append("  mean score: " + ", ".join(f"{k} {v:.4f}" for k, v in self.means.items()))
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_dict(self):
        return {"tool": TOOL, "verdict": self.verdict, "memory": self.memory, "replicates": self.replicates,
                "tasks": self.tasks, "level": self.level, "t_crit": self.t_crit, "margin": self.margin,
                "binding_reference": self.binding, "contrasts": self.contrasts, "means": self.means,
                "warnings": list(self.warnings)}


def verdict(scores, memory="memory", references=None, level=0.95, t_crit=None, no_memory_ref=None,
            replay_ref=None, spread_ratio=2.0):
    """scores: dict arm -> array-like (R, n), paired by replicate (row) and task (column).
    references: arms to beat (default: every arm except `memory`). level: two-sided level of each interval.
    t_crit: override the t critical value (for reproducing a fixed table).
    no_memory_ref, replay_ref: names of the no-memory and replay arms, if you want to state them rather than
    have them guessed from the names (each must be one of the references).
    spread_ratio: how many times the task-noise standard error the between-replicate spread must exceed before
    a sign disagreement is flagged (scale-free; see the module docstring)."""
    if not isinstance(scores, dict) or memory not in scores:
        raise ValueError(f"scores must be a dict with the memory arm '{memory}'")
    refs = [a for a in scores if a != memory] if references is None else list(references)
    if not refs:
        raise ValueError("need at least one reference arm (for example none and replay)")
    missing = [r for r in refs if r not in scores]
    if missing or memory in refs:
        raise ValueError(f"reference arms missing or equal to the memory arm: {missing or memory}")
    if not (0.5 < float(level) < 1):
        raise ValueError("level must be between 0.5 and 1")
    for nm, val in (("no_memory_ref", no_memory_ref), ("replay_ref", replay_ref)):
        if val is not None and val not in refs:
            raise ValueError(f"{nm} '{val}' is not one of the references {refs}")
    if not (float(spread_ratio) > 0):
        raise ValueError("spread_ratio must be positive")
    arr = {}
    for a in [memory] + refs:
        x = np.asarray(scores[a], dtype=float)
        if x.ndim != 2:
            raise ValueError(f"arm '{a}' must be a 2-D array (replicates, tasks)")
        if not np.all(np.isfinite(x)):
            raise ValueError(f"arm '{a}' has missing or non-finite scores; every replicate needs every task")
        arr[a] = x
    shape = arr[memory].shape
    if any(x.shape != shape for x in arr.values()):
        raise ValueError(f"all arms must share one shape (replicates, tasks); got "
                         f"{ {a: x.shape for a, x in arr.items()} }")
    R, n = shape
    if R < 3:
        raise ValueError(f"{R} replicates; at least 3 are needed (6 or more recommended)")
    if n < 1:
        raise ValueError("no tasks")
    t = float(t_crit) if t_crit is not None else t_quantile(1 - (1 - level) / 2, R - 1)
    contrasts, warns = {}, []
    for r in refs:
        d = arr[memory] - arr[r]
        m = d.mean(1)                                           # replicate-level mean differences
        se = m.std(ddof=1) / math.sqrt(R)
        task_se = math.sqrt(float(d.var(axis=1, ddof=1).mean()) / n) if n > 1 else 0.0
        between = float(m.std(ddof=1))
        contrasts[r] = {"diff": float(m.mean()), "lo": float(m.mean() - t * se), "hi": float(m.mean() + t * se),
                        "se": float(se), "replicate_min": float(m.min()), "replicate_max": float(m.max()),
                        "replicate_diffs": [float(v) for v in m], "between_replicate_sd": between,
                        "task_noise_se": task_se,
                        "spread_ratio": (between / task_se) if task_se > 0 else (math.inf if between > 0 else 0.0)}
    lo = min(c["lo"] for c in contrasts.values())
    hi = min(c["hi"] for c in contrasts.values())
    v = "necessary" if lo > 0 else ("burden" if hi < 0 else "neutral")
    binding = min(contrasts, key=lambda k: contrasts[k]["diff"])
    if R < 6:
        warns.append(f"only {R} replicates: a memory whose warm-up set locks in a right or wrong rule can look "
                     "consistent by luck, and the interval cannot see it. Use 6 or more.")
    for r, c in contrasts.items():
        if c["replicate_min"] < 0 < c["replicate_max"] and c["spread_ratio"] > float(spread_ratio):
            warns.append(f"vs {r}: replicates disagree in sign (range {c['replicate_min']:+.3f} to "
                         f"{c['replicate_max']:+.3f}, spread {c['spread_ratio']:.1f} times task noise); "
                         "memory may be path-dependent, add replicates")
    if v == "neutral":
        warns.append("Neutral means the data cannot separate memory from its strongest reference, not that "
                     "there is no effect; with few replicates real gains are often Neutral")
    has_none = no_memory_ref is not None or any(_norm(k) in NO_MEMORY_NAMES for k in refs)
    has_replay = replay_ref is not None or any("replay" in _norm(k) or "history" in _norm(k) for k in refs)
    if not (has_none and has_replay):
        warns.append("MemVerdict compares against both no memory and history replay; one of them seems absent "
                     "(name them with no_memory_ref / replay_ref if they are there under other names)")
    return Report(v, memory, R, n, float(level), t, float(contrasts[binding]["diff"]), binding, contrasts,
                  {a: float(x.mean()) for a, x in arr.items()}, warns)


def _records(data, cols):
    if hasattr(data, "to_dict"):
        missing = [c for c in cols if c not in data.columns]
        if missing:
            raise ValueError(f"columns not found: {missing}")
        return data[cols].to_dict("records")
    rows = list(data)
    for row in rows:
        if any(c not in row for c in cols):
            raise ValueError(f"every row needs columns {cols}")
    return rows


def from_long(data, arm="arm", replicate="replicate", task="task", score="score", memory="memory",
              references=None, level=0.95, no_memory_ref=None, replay_ref=None, spread_ratio=2.0):
    """Long format: one row per (arm, replicate, task) with a score. A pandas DataFrame or a list of dicts."""
    rows = _records(data, [arm, replicate, task, score])
    cells = {}
    for row in rows:
        key = (str(row[arm]), str(row[replicate]), str(row[task]))
        if key in cells:
            raise ValueError(f"duplicate row for arm/replicate/task {key}")
        try:
            cells[key] = float(row[score])
        except (TypeError, ValueError):
            raise ValueError(f"score {row[score]!r} is not a number")
    arms = sorted({k[0] for k in cells})
    reps_ = sorted({k[1] for k in cells})
    tasks = sorted({k[2] for k in cells})
    scores = {}
    for a in arms:
        x = np.full((len(reps_), len(tasks)), np.nan)
        for i, r in enumerate(reps_):
            for j, t in enumerate(tasks):
                x[i, j] = cells.get((a, r, t), np.nan)
        scores[a] = x
    return verdict(scores, memory=memory, references=references, level=level, no_memory_ref=no_memory_ref,
                   replay_ref=replay_ref, spread_ratio=spread_ratio)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Replicate-aware memory verdict (Necessary / Neutral / Burden).")
    ap.add_argument("csv")
    ap.add_argument("--arm", default="arm")
    ap.add_argument("--replicate", default="replicate")
    ap.add_argument("--task", default="task")
    ap.add_argument("--score", default="score")
    ap.add_argument("--memory", default="memory")
    ap.add_argument("--references", default=None, help="comma-separated; default every other arm")
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--no-memory-ref", default=None, help="name of the no-memory arm (skips name guessing)")
    ap.add_argument("--replay-ref", default=None, help="name of the history-replay arm (skips name guessing)")
    ap.add_argument("--spread-ratio", type=float, default=2.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    refs = [r.strip() for r in a.references.split(",") if r.strip()] if a.references else None
    rep = from_long(rows, a.arm, a.replicate, a.task, a.score, a.memory, refs, a.level, a.no_memory_ref,
                    a.replay_ref, a.spread_ratio)
    print(json.dumps(rep.to_dict(), indent=1) if a.json else rep.summary())
    return rep


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        sys.exit(f"memory_verdict: {e}")
