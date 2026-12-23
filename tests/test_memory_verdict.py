"""Tests for memory_verdict: it must reproduce the case study's verdict rule exactly and refuse bad input.

Run: python test_memory_verdict.py   (or pytest)"""
from conftest import load_study
import csv
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

inv = load_study()
import agent_memory_check as mv


def test_t_quantile_matches_tables():
    for df, want in inv.T975.items():
        assert abs(mv.t_quantile(0.975, df) - want) < 1e-3, (df, mv.t_quantile(0.975, df))
    assert abs(mv.t_quantile(0.975, 10000) - 1.960) < 1e-3
    assert abs(mv.t_quantile(0.95, 4) - 2.132) < 1e-3


def test_reproduces_investigation_rule_exactly():
    rng = np.random.default_rng(5)
    for R, tau, shift, shape in ((3, 1.0, 0.0, "normal"), (5, 0.5, 0.5, "normal"), (10, 1.5, 0.7, "bimodal")):
        none, replay, mem = inv.simulate(rng, 60, R, 100, tau, shift, shape)
        for s in range(60):
            D1, D2 = mem[s] - none[s], mem[s] - replay[s]
            lo, hi, his = inv.iut_t(D1, D2)
            want = inv.verdict_from(lo, min(his))
            rep = mv.verdict({"memory": mem[s], "none": none[s], "replay": replay[s]}, t_crit=inv.T975[R - 1])
            assert rep.verdict == want
            got_lo = min(c["lo"] for c in rep.contrasts.values())
            assert abs(got_lo - lo) < 1e-12
            assert abs(min(c["hi"] for c in rep.contrasts.values()) - min(his)) < 1e-12


def test_round1_iut_rate_reproduced():
    """Round 1, tau 0.5, the intersection-union rule: the tool gives the same false-Necessary share as
    investigate.run_methods on a re-simulated batch with the same seed."""
    rng_a, rng_b = np.random.default_rng(99), np.random.default_rng(99)
    none, replay, mem = inv.simulate(rng_a, 150, 5, 100, 0.5)
    want = inv.run_methods(none, replay, mem, rng_a, ["iut_t"])["iut_t"]["necessary"]
    none2, replay2, mem2 = inv.simulate(rng_b, 150, 5, 100, 0.5)
    got = np.mean([mv.verdict({"memory": mem2[s], "none": none2[s], "replay": replay2[s]},
                              t_crit=inv.T975[4]).verdict == "necessary" for s in range(150)])
    assert got == want


def test_clear_gain_and_clear_loss():
    rng = np.random.default_rng(3)
    base = rng.random((6, 300)) < 0.5
    good = {"memory": (rng.random((6, 300)) < 0.8).astype(float), "none": base.astype(float),
            "replay": (rng.random((6, 300)) < 0.55).astype(float)}
    assert mv.verdict(good).verdict == "necessary"
    bad = dict(good, memory=(rng.random((6, 300)) < 0.3).astype(float))
    rep = mv.verdict(bad)
    assert rep.verdict == "burden" and rep.binding == "replay"
    assert "BURDEN" in rep.summary() and rep.to_dict()["tool"].startswith("memory_verdict")


def test_long_format_and_cli_agree():
    rng = np.random.default_rng(11)
    none, replay, mem = inv.simulate(rng, 1, 5, 40, 0.5, 0.5)
    rows = [{"arm": a, "seed": f"s{r}", "task": f"t{j:02d}", "passed": int(x[0, r, j])}
            for a, x in (("memory", mem), ("none", none), ("replay", replay)) for r in range(5) for j in range(40)]
    rng.shuffle(rows)                                              # order must not matter
    arr = mv.verdict({"memory": mem[0], "none": none[0], "replay": replay[0]})
    long = mv.from_long(rows, arm="arm", replicate="seed", task="task", score="passed")
    assert long.verdict == arr.verdict and abs(long.margin - arr.margin) < 1e-12
    try:
        import pandas as pd
        df = mv.from_long(pd.DataFrame(rows), arm="arm", replicate="seed", task="task", score="passed")
        assert abs(df.margin - arr.margin) < 1e-12
    except ImportError:
        pass
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "seed", "task", "passed"])
        w.writeheader()
        w.writerows(rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rep = mv.main([f.name, "--replicate", "seed", "--score", "passed"])
    os.unlink(f.name)
    assert abs(rep.margin - arr.margin) < 1e-12 and "verdict" in buf.getvalue()


def test_warnings():
    rng = np.random.default_rng(2)
    x = lambda p: (rng.random((3, 50)) < p).astype(float)
    rep = mv.verdict({"memory": x(.5), "none": x(.5), "replay": x(.5)})
    assert any("only 3 replicates" in w for w in rep.warnings)
    rep = mv.verdict({"memory": x(.5), "filler": x(.5)}, references=["filler"])
    assert any("no memory and history replay" in w for w in rep.warnings)


def test_sign_warning_is_scale_free():
    """The sign-disagreement warning compares the between-replicate spread with task noise, so multiplying every
    score by a constant (pass/fail to 0-100, or to 0.01) must not change it. A bimodal warm-up effect is flagged;
    no warm-up effect is not."""
    rng = np.random.default_rng(7)
    none, replay, mem = inv.simulate(rng, 1, 6, 100, 1.5, 0.0, "bimodal")
    base = {"memory": mem[0], "none": none[0], "replay": replay[0]}
    for k in (1.0, 100.0, 0.01):
        rep = mv.verdict({a: x * k for a, x in base.items()})
        flagged = [w for w in rep.warnings if "disagree in sign" in w]
        diffs = rep.contrasts["replay"]["replicate_diffs"]
        if min(diffs) < 0 < max(diffs):
            assert any("vs replay" in w for w in flagged), (k, rep.warnings)
        assert abs(rep.contrasts["replay"]["spread_ratio"] -
                   mv.verdict(base).contrasts["replay"]["spread_ratio"]) < 1e-9
    quiet = 0
    for s in range(40):
        none, replay, mem = inv.simulate(rng, 1, 5, 100, 0.0)
        for k in (1.0, 100.0):
            rep = mv.verdict({"memory": mem[0] * k, "none": none[0] * k, "replay": replay[0] * k})
            quiet += not any("disagree in sign" in w for w in rep.warnings)
    assert quiet >= 76, quiet                       # rarely flagged without a warm-up effect, at any scale


def test_reference_names():
    rng = np.random.default_rng(4)
    x = lambda: (rng.random((5, 30)) < 0.5).astype(float)
    for nm in ("none", "no-memory", "no_memory", "nomemory", "No Memory", "baseline"):
        rep = mv.verdict({"memory": x(), nm: x(), "history_replay": x()})
        assert not any("seems absent" in w for w in rep.warnings), nm
    rep = mv.verdict({"memory": x(), "plain": x(), "recent": x()})
    assert any("seems absent" in w for w in rep.warnings)
    rep = mv.verdict({"memory": x(), "plain": x(), "recent": x()}, no_memory_ref="plain", replay_ref="recent")
    assert not any("seems absent" in w for w in rep.warnings)
    assert _raises(lambda: mv.verdict({"memory": x(), "plain": x()}, no_memory_ref="none"))


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_rejects_bad_input():
    ok = np.zeros((5, 10))
    assert _raises(lambda: mv.verdict({"memory": ok}))                                      # no reference
    assert _raises(lambda: mv.verdict({"none": ok, "replay": ok}))                          # no memory arm
    assert _raises(lambda: mv.verdict({"memory": np.zeros((2, 10)), "none": np.zeros((2, 10))}))  # 2 replicates
    assert _raises(lambda: mv.verdict({"memory": ok, "none": np.zeros((5, 9))}))            # shape mismatch
    assert _raises(lambda: mv.verdict({"memory": np.zeros(10), "none": np.zeros(10)}))      # 1-D
    nan = ok.copy(); nan[0, 0] = np.nan
    assert _raises(lambda: mv.verdict({"memory": nan, "none": ok}))                         # missing cell
    assert _raises(lambda: mv.verdict({"memory": ok, "none": ok}, references=["replay"]))   # unknown reference
    assert _raises(lambda: mv.verdict({"memory": ok, "none": ok}, level=1.5))
    assert _raises(lambda: mv.verdict("not a dict"))
    rows = [{"arm": "memory", "replicate": 1, "task": 1, "score": "x"}]
    assert _raises(lambda: mv.from_long(rows))                                               # non-numeric score
    dup = [{"arm": "memory", "replicate": 1, "task": 1, "score": 1}] * 2
    assert _raises(lambda: mv.from_long(dup))                                                # duplicate row
    gap = [{"arm": a, "replicate": r, "task": t, "score": 1} for a in ("memory", "none") for r in range(3)
           for t in range(4) if not (a == "none" and r == 0 and t == 0)]
    assert _raises(lambda: mv.from_long(gap))                                                # missing cell
    assert _raises(lambda: mv.from_long([{"arm": "memory"}]))                                # missing column
    assert _raises(lambda: mv.t_quantile(0.3, 4))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
