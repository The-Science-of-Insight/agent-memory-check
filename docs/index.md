# agent-memory-check

[![CI](https://github.com/The-Science-of-Insight/agent-memory-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/agent-memory-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-agent-memory-check.svg)](https://pypi.org/project/soi-agent-memory-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/agent-memory-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, replicate-level t intervals mostly kept memory verdicts near nominal error rates.**

memory_verdict is a Python library that says whether an agent's memory beats both no memory and history replay by more than run-to-run noise. Given per-task scores for each arm from at least three (ideally six or more) reruns with fresh seeds and warm-up sets, it returns Necessary, Neutral or Burden with intervals and warnings. Tested on simulated data only.

In its case study, and in the docstring below, this tool is called `memory_verdict`. Import it as `agent_memory_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agent systems case study (2026-12-11): [overview](https://insight.agenticstandardmodel.ai/agents/2026-12-11/case/) · [paper](https://insight.agenticstandardmodel.ai/agents/2026-12-11/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/agents/2026-12-11/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/agents/2026-12-11/case/graph/).

## Install

```bash
pip install soi-agent-memory-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import agent_memory_check
```

```bash
agent-memory-check --help          # or: python -m agent_memory_check --help
```

| Function |
|---|
| `t_cdf(t, df)` |
| `t_quantile(p, df)` |
| `verdict(scores, memory="memory", references=None, level=0.95, t_crit=None, no_memory_ref=None, replay_ref=None, spread_ratio=2.0)` |
| `from_long(data, arm="arm", replicate="replicate", task="task", score="score", memory="memory", references=None, level=0.95, no_memory_ref=None, replay_ref=None, spread_ratio=2.0)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
memory_verdict 0.1.0: should this agent keep its memory? A replicate-aware verdict against fair controls.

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/agent-memory-check/](https://the-science-of-insight.github.io/agent-memory-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
