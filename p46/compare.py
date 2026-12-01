"""Functional distances between runs: JS / top-1 at matched step and matched loss,
the seed-noise floor, onset detection, and the prediction-space embedding (F6)."""
import itertools
import json
import os

import numpy as np


def load_run(run_dir):
    with open(os.path.join(run_dir, "eval.json")) as f:
        ev = json.load(f)
    ev["logp"] = np.load(os.path.join(run_dir, "probe_logp.npy"), mmap_mode="r")
    ev["dir"] = run_dir
    return ev


def js_top1(lp_a, lp_b, chunk=512):
    """Mean JS divergence (nats) and top-1 agreement between two [N, V] log-prob arrays."""
    js, agree = 0.0, 0.0
    n = len(lp_a)
    for i in range(0, n, chunk):
        a = np.asarray(lp_a[i:i + chunk], dtype=np.float64)
        b = np.asarray(lp_b[i:i + chunk], dtype=np.float64)
        pa, pb = np.exp(a), np.exp(b)
        m = 0.5 * (pa + pb)
        lm = np.log(np.maximum(m, 1e-300))
        js += (0.5 * (pa * (a - lm)).sum(1) + 0.5 * (pb * (b - lm)).sum(1)).sum()
        agree += (a.argmax(1) == b.argmax(1)).sum()
    return js / n, agree / n


def first_reach(losses, level):
    """Index of the first checkpoint whose held-out loss is <= level (None if never)."""
    for i, l in enumerate(losses):
        if l <= level:
            return i
    return None


# Matching tolerance (nats): a run is "at" loss level l at the checkpoint whose held-out loss is
# nearest to l, and only if that loss is within MATCH_TOL of l. Otherwise the point is left out (NaN),
# so two runs are compared at most 2 x MATCH_TOL apart in loss. (Earlier versions took the first
# checkpoint at or below l, which with sparse early checkpoints could overshoot by ~0.3 nats.)
MATCH_TOL = 0.05


def match(losses, level, tol=None):
    tol = MATCH_TOL if tol is None else tol
    d = np.abs(np.asarray(losses, dtype=float) - level)
    i = int(np.nanargmin(d))
    return i if d[i] <= tol else None


def loss_grid(runs, n=40):
    """Loss levels reached by every run, from just below init loss to the best common loss."""
    hi = min(r["loss"][1] for r in runs)  # skip step 0, where all runs are identical
    lo = max(min(r["loss"]) for r in runs)
    return np.linspace(hi, lo, n)


def matched_step(ra, rb):
    steps = sorted(set(ra["steps"]) & set(rb["steps"]))
    out = []
    for s in steps:
        i, j = ra["steps"].index(s), rb["steps"].index(s)
        out.append((s, *js_top1(ra["logp"][i], rb["logp"][j])))
    return np.array(out)  # columns: step, js, top1


def matched_loss(ra, rb, grid):
    out = []
    for l in grid:
        i, j = match(ra["loss"], l), match(rb["loss"], l)
        if i is None or j is None:
            out.append((l, np.nan, np.nan, np.nan, np.nan))
            continue
        js, t1 = js_top1(ra["logp"][i], rb["logp"][j])
        out.append((l, js, t1, ra["steps"][i], rb["steps"][j]))
    return np.array(out)  # columns: loss, js, top1, step_a, step_b


def summarize(curves):
    c = np.stack(curves)
    return np.nanmean(c, 0), (np.nanstd(c, 0, ddof=1) if len(c) > 1 else np.zeros(c.shape[1:]))


def onset(levels, d_ab, floor_mean, floor_sd, k=2.0, consecutive=2, tol=0.005):
    """Onset of separation along the matched-loss grid (in training order).

    The band is floor mean + k sd, plus an absolute tolerance `tol` (nats) so that
    differences of ~1e-3 nats at the very start, where the floor is ~0, do not count.
    Returns (first, lasting): `first` is the first index where D_AB is above the band
    for `consecutive` grid points; `lasting` is the first index after which it never
    returns to the band. Either is None if it does not happen.
    """
    above = d_ab > floor_mean + k * floor_sd + tol
    first = next((i for i in range(len(levels) - consecutive + 1) if above[i:i + consecutive].all()), None)
    lasting = None
    for i in range(len(levels) - 1, -1, -1):
        if not above[i]:
            break
        lasting = i
    if lasting is not None and lasting > len(levels) - consecutive:
        lasting = None
    return first, lasting


def _step_at(r, level):
    i = match(r["loss"], level)
    return r["steps"][i if i is not None else first_reach(r["loss"], level)]


def analyze(runs_by_opt, n_grid=60):
    """runs_by_opt: {opt: {seed: run}}. Every optimizer must have the same seeds."""
    opts = list(runs_by_opt)
    seeds = sorted(next(iter(runs_by_opt.values())))
    all_runs = [r for d in runs_by_opt.values() for r in d.values()]
    grid = loss_grid(all_runs, n_grid)
    res = {"grid": grid.tolist(), "opts": opts, "seeds": seeds, "floor": {}, "pair": {}}
    for o in opts:
        st, ml = [], []
        for s1, s2 in itertools.combinations(seeds, 2):
            st.append(matched_step(runs_by_opt[o][s1], runs_by_opt[o][s2]))
            ml.append(matched_loss(runs_by_opt[o][s1], runs_by_opt[o][s2], grid))
        res["floor"][o] = {"step": [a.tolist() for a in st], "loss": [a.tolist() for a in ml]}
    for a, b in itertools.combinations(opts, 2):
        st = [matched_step(runs_by_opt[a][s], runs_by_opt[b][s]) for s in seeds]
        ml = [matched_loss(runs_by_opt[a][s], runs_by_opt[b][s], grid) for s in seeds]
        d_ab = np.nanmean(np.stack([m[:, 1] for m in ml]), 0)
        fl = np.stack([np.array(m)[:, 1] for o in (a, b) for m in res["floor"][o]["loss"]])
        fm, fs = np.nanmean(fl, 0), np.nanstd(fl, 0, ddof=1)
        info = {}
        for kind, i in zip(("first", "lasting"), onset(grid, d_ab, fm, fs)):
            if i is None:
                info[kind] = None
                continue
            l_star = grid[i]
            info[kind] = {"loss": float(l_star),
                          "step_" + a: [_step_at(runs_by_opt[a][s], l_star) for s in seeds],
                          "step_" + b: [_step_at(runs_by_opt[b][s], l_star) for s in seeds]}
        res["pair"][f"{a}-{b}"] = {"step": [x.tolist() for x in st], "loss": [x.tolist() for x in ml],
                                   "onset": info}
    return res


def trajectory_embedding(runs, n_pos=128, seed=0):
    """PCA of checkpoints in prediction space. Each checkpoint is represented by
    sqrt(p(.|c)) over a subset of probe positions, so Euclidean distance is
    (proportional to) the Hellinger distance between predictive distributions."""
    rng = np.random.default_rng(seed)
    n = runs[0]["logp"].shape[1]
    pos = np.sort(rng.choice(n, n_pos, replace=False))
    rows, idx = [], []
    for k, r in enumerate(runs):
        for i in range(len(r["steps"])):
            rows.append(np.exp(0.5 * np.asarray(r["logp"][i][pos], dtype=np.float32)).ravel())
            idx.append((k, i))
    X = np.stack(rows)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    Z = U[:, :2] * S[:2]
    ev = (S[:2] ** 2 / (S ** 2).sum()).tolist()
    return Z, idx, ev
