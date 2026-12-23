"""Benchmark case for memory_verdict: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import agent_memory_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    base = rng.normal(0.5, 0.1, (5, n))
    scores = {"memory": base + 0.02, "no_memory": base, "replay": base + 0.01}
    return lambda: tool.verdict(scores)
