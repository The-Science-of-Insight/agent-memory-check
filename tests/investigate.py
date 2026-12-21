"""Active synthesis: our own investigation, bounded at four rounds.

Agent Systems, issue 9 (2026-12-11), theme "Where stored memory actually helps an agent". Our own
simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a team runs a memory arm against no-memory and history-replay controls over a few
seeds or warm-up sets, which way of computing the verdict's interval keeps it from calling memory necessary
when it is not, and how many replicates does a real gain need? No expected answer was set. Each round's
question was chosen after reading the previous round's result, and every round is reported.

A simulated evaluation has n tasks and R replicates. A replicate is one full rerun of every arm with its own
seed; for the memory arm it also has its own warm-up set, so the memory's effect can shift from replicate to
replicate (the "warm-up lottery"). Outcomes are pass or fail per task. The margin is the memory arm's pass
rate minus the stronger of the two references (no memory, replay), as in the MemVerdict rule.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)
"""
import json, sys, time
import numpy as np

SEED, SCALE = 20261211, 1.0
T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 7: 2.365, 9: 2.262, 19: 2.093}   # t quantiles, df = R - 1


def reps(n):
    return max(100, int(n * SCALE))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(rng, S, R, n, tau, shift=0.0, shape="normal", gap=0.4):
    """S evaluations, each R replicates x n tasks. Returns pass/fail arrays (S, R, n) for none, replay, memory.
    Task difficulty is shared by all arms. The memory arm gets a replicate effect u_r on the logit scale:
    normal(0, tau), or for shape "bimodal" +tau or -tau with equal chance (a warm-up set that locks in a
    right or a wrong rule)."""
    a = rng.normal(0, 1, (S, 1, n))
    if shape == "normal":
        u = rng.normal(0, tau, (S, R, 1))
    else:
        u = tau * rng.choice([-1.0, 1.0], (S, R, 1))
    none = rng.random((S, R, n)) < sigmoid(a - gap)
    replay = rng.random((S, R, n)) < sigmoid(a)
    mem = rng.random((S, R, n)) < sigmoid(a + shift + u)
    return none.astype(float), replay.astype(float), mem.astype(float)


def true_margin(tau, shift=0.0, shape="normal", gap=0.4, m=400000, seed=1):
    """The population margin E[p_mem] - max(E[p_none], E[p_replay]), by a large Monte Carlo."""
    r = np.random.default_rng(seed)
    a = r.normal(0, 1, m)
    u = r.normal(0, tau, m) if shape == "normal" else tau * r.choice([-1.0, 1.0], m)
    return float(sigmoid(a + shift + u).mean() - max(sigmoid(a - gap).mean(), sigmoid(a).mean()))


def margin_point(D1, D2):
    """D1, D2: (R, n) paired differences memory - none and memory - replay."""
    return min(D1.mean(), D2.mean())


def boot_task(D1, D2, rng, B=400):
    """Percentile interval resampling tasks only (replicates averaged first)."""
    d1, d2 = D1.mean(0), D2.mean(0)
    n = d1.size
    ti = rng.integers(0, n, (B, n))
    st = np.minimum(d1[ti].mean(1), d2[ti].mean(1))
    return np.percentile(st, [2.5, 97.5])


def boot_cluster(D1, D2, rng, B=400):
    """Two-level percentile interval: resample replicates, then tasks."""
    R, n = D1.shape
    ri = rng.integers(0, R, (B, R))[:, :, None]
    ti = rng.integers(0, n, (B, n))[:, None, :]
    st = np.minimum(D1[ri, ti].mean((1, 2)), D2[ri, ti].mean((1, 2)))
    return np.percentile(st, [2.5, 97.5])


def iut_t(D1, D2):
    """Intersection-union rule on replicate means: for each reference, a t interval over the R replicate-level
    mean differences. Necessary needs both lower bounds above 0; Burden needs either upper bound below 0.
    Each bound is one-sided at 2.5%, so a false Necessary is at most 2.5% (intersection-union) and a false
    Burden at most 5% (Bonferroni over the two references)."""
    R = D1.shape[0]
    t = T975[R - 1] if R - 1 in T975 else 1.96
    lo, hi = [], []
    for D in (D1, D2):
        m = D.mean(1)
        se = m.std(ddof=1) / np.sqrt(R)
        lo.append(m.mean() - t * se)
        hi.append(m.mean() + t * se)
    return min(lo), min(hi), hi


def verdict_from(lo, hi):
    return "necessary" if lo > 0 else ("burden" if hi < 0 else "neutral")


def run_methods(none, replay, mem, rng, methods, B=400):
    """Verdict share per method over S simulated evaluations."""
    S = none.shape[0]
    counts = {m: {"necessary": 0, "neutral": 0, "burden": 0} for m in methods}
    for s in range(S):
        D1, D2 = mem[s] - none[s], mem[s] - replay[s]
        for m in methods:
            if m == "single_run":
                lo, hi = boot_task(D1[:1], D2[:1], rng, B)
            elif m == "best_of_pools":
                k = int(np.argmax(mem[s].mean(1)))
                lo, hi = boot_task(D1[k:k + 1], D2[k:k + 1], rng, B)
            elif m == "pooled_tasks":
                lo, hi = boot_task(D1, D2, rng, B)
            elif m == "cluster":
                lo, hi = boot_cluster(D1, D2, rng, B)
            elif m == "iut_t":
                lo, hi, his = iut_t(D1, D2)
                hi = min(his)
            counts[m][verdict_from(lo, hi)] += 1
    return {m: {k: v / S for k, v in c.items()} for m, c in counts.items()}


# ---------- Round 1 ----------
def round1(rng):
    """True margin near zero; memory's effect varies by replicate with spread tau. How often does each interval
    method call memory Necessary? 5 replicates, 100 tasks."""
    out = {}
    methods = ["single_run", "best_of_pools", "pooled_tasks", "cluster", "iut_t"]
    for tau in (0.0, 0.5, 1.0):
        S = reps(1000)
        none, replay, mem = simulate(rng, S, 5, 100, tau)
        res = run_methods(none, replay, mem, rng, methods)
        out[f"tau{int(tau * 10):02d}"] = {"true_margin": true_margin(tau), "S": S,
                                         "mc_se_at_2p5": float(np.sqrt(.025 * .975 / S)),   # added after review 1
                                         **{m: res[m] for m in methods}}
    return out


# ---------- Round 2 ----------
def round2(rng):
    """The two methods that held their error in round 1: false Necessary with only 3 replicates, and the share
    of evaluations that call a real gain Necessary with 3, 5 or 10 replicates. tau 0.5 unless stated."""
    out = {}
    methods = ["cluster", "iut_t"]
    for R in (3, 5, 10):
        for name, shift, tau in (("null_tau10", 0.0, 1.0), ("gain05", 0.25, 0.5), ("gain10", 0.5, 0.5)):
            if name == "null_tau10" and R != 3:
                continue
            S = reps(600)
            none, replay, mem = simulate(rng, S, R, 100, tau, shift)
            res = run_methods(none, replay, mem, rng, methods)
            out[f"R{R}_{name}"] = {"true_margin": true_margin(tau, shift), "S": S, **{m: res[m] for m in methods}}
    return out


# ---------- Round 3 ----------
def simulate_k(rng, S, R, n, tau, K, gap=0.4):
    """Like simulate, with K memory designs that all have zero average effect, sharing tasks and references."""
    a = rng.normal(0, 1, (S, 1, n))
    none = (rng.random((S, R, n)) < sigmoid(a - gap)).astype(float)
    replay = (rng.random((S, R, n)) < sigmoid(a)).astype(float)
    mems = [(rng.random((S, R, n)) < sigmoid(a + rng.normal(0, tau, (S, R, 1)))).astype(float) for _ in range(K)]
    return none, replay, mems


def round3(rng):
    """A team tries 4 memory designs, none better than replay on average, and keeps the best. False Necessary
    when the verdict uses the same data, held-out tasks from the same runs, or held-out replicates (fresh
    warm-up sets). 10 replicates x 200 tasks; the intersection-union t rule."""
    out = {}
    R, n, K = 10, 200, 4
    for tau in (0.5, 1.0):
        S = reps(1000)
        none, replay, mems = simulate_k(rng, S, R, n, tau, K)
        cnt = {k: 0 for k in ("no_selection", "same_data", "task_split", "replicate_split")}
        for s in range(S):
            M = np.stack([m[s] for m in mems])                          # (K, R, n)
            def nec(k, rs, ts):
                D1 = M[k][rs][:, ts] - none[s][rs][:, ts]
                D2 = M[k][rs][:, ts] - replay[s][rs][:, ts]
                return iut_t(D1, D2)[0] > 0
            allr, half_r, rest_r = np.arange(R), np.arange(R // 2), np.arange(R // 2, R)
            allt, half_t, rest_t = np.arange(n), np.arange(n // 2), np.arange(n // 2, n)
            cnt["no_selection"] += nec(0, rest_r, allt)
            cnt["same_data"] += nec(int(np.argmax(M.mean((1, 2)))), allr, allt)
            cnt["task_split"] += nec(int(np.argmax(M[:, :, half_t].mean((1, 2)))), allr, rest_t)
            cnt["replicate_split"] += nec(int(np.argmax(M[:, half_r].mean((1, 2)))), rest_r, allt)
        out[f"tau{int(tau * 10):02d}"] = {"S": S, **{k: v / S for k, v in cnt.items()}}
    return out


# ---------- Round 4 ----------
def round4(rng):
    """Path-dependent memory: each warm-up set locks in a right or a wrong rule (logit +1.5 or -1.5 with equal
    chance), as in the seed-to-seed swings the papers report. False Necessary with zero average margin, and the
    share calling a gain of about 10 points Necessary, with 3, 5 or 10 replicates; also how far apart the
    replicate-level margins of one evaluation typically lie."""
    out = {}
    methods = ["cluster", "iut_t"]
    for R in (3, 5, 10):
        for name, shift in (("null", 0.0), ("gain10", 0.7)):
            S = reps(600)
            none, replay, mem = simulate(rng, S, R, 100, 1.5, shift, shape="bimodal")
            res = run_methods(none, replay, mem, rng, methods)
            rng_m = (mem.mean(2) - replay.mean(2))
            spread = np.median(rng_m.max(1) - rng_m.min(1))
            out[f"R{R}_{name}"] = {"true_margin": true_margin(1.5, shift, "bimodal"), "S": S,
                                   "median_replicate_range": float(spread), "mc_se_at_2p5": float(np.sqrt(.025 * .975 / S)),
                                   **{m: res[m] for m in methods}}
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = r
    json.dump(out, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])
