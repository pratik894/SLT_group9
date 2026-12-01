"""Representation distances between runs: GULP (several lambdas), CCA, CKA and Procrustes,
layer by layer, at matched step and matched loss, against the seed-noise floor.

Mirrors compare.py (which does the same for output distributions with JS divergence), so the two
analyses use the same loss grid, the same matching rule and the same onset rule.
Needs reps.npy / reps_meta.json from p46/reps.py in every run folder.
Run: python3 -m p46.compare_reps --runs runs/main --out figures_gulp
"""
import argparse
import functools
import glob
import itertools
import json
import os
import time

import numpy as np
import torch

from .compare import MATCH_TOL, first_reach, loss_grid, match
from .gulp import DEFAULT_LAMBDAS, Rep, classical_mds, distances, gulp_only, metric_names

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_run(run_dir):
    with open(os.path.join(run_dir, "reps_meta.json")) as f:
        r = json.load(f)
    r["reps"] = np.load(os.path.join(run_dir, "reps.npy"), mmap_mode="r")
    r["dir"] = run_dir
    r["buckets"] = np.array(r["buckets"])
    return r


def load_runs(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*_s*"))):
        if not os.path.exists(os.path.join(d, "reps.npy")):
            continue
        r = load_run(d)
        runs.setdefault(r["opt"], {})[r["data_seed"]] = r
    order = [o for o in ("sgd", "adamw", "lion") if o in runs] + [o for o in runs if o not in ("sgd", "adamw", "lion")]
    return {o: runs[o] for o in order}


_RUNS = {}


@functools.lru_cache(maxsize=256)
def _rep(run_dir, i, layer, subset=None):
    X = np.asarray(_RUNS[run_dir]["reps"][i, layer], dtype=np.float32)
    if subset is not None:
        X = X[np.frombuffer(subset, dtype=np.int64)]
    return Rep(X, device=DEVICE)


def rep(r, i, layer, subset=None):
    _RUNS[r["dir"]] = r
    return _rep(r["dir"], i, layer, None if subset is None else np.asarray(subset, np.int64).tobytes())


def dist_all(ra, i, rb, j, layers, lambdas, subset=None):
    return np.stack([distances(rep(ra, i, l, subset), rep(rb, j, l, subset), lambdas) for l in layers])


def matched_step(ra, rb, layers, lambdas):
    steps = sorted(set(ra["steps"]) & set(rb["steps"]))
    D = [dist_all(ra, ra["steps"].index(s), rb, rb["steps"].index(s), layers, lambdas) for s in steps]
    return {"x": steps, "D": np.stack(D)}


def matched_loss(ra, rb, grid, layers, lambdas, n_metrics):
    D, sa, sb, gap = [], [], [], []
    for l in grid:
        i, j = match(ra["loss"], l), match(rb["loss"], l)
        if i is None or j is None:
            D.append(np.full((len(layers), n_metrics), np.nan))
            sa.append(None)
            sb.append(None)
            gap.append(None)
            continue
        D.append(dist_all(ra, i, rb, j, layers, lambdas))
        sa.append(ra["steps"][i])
        sb.append(rb["steps"][j])
        gap.append(float(ra["loss"][i] - rb["loss"][j]))
    return {"x": list(map(float, grid)), "D": np.stack(D), "step_a": sa, "step_b": sb, "loss_gap": gap}


def onset(d_ab, fm, fs, k=2.0, rel=0.1, consecutive=2):
    """Same rule as compare.onset, but scale free: D_AB must exceed both floor mean + k sd and
    (1 + rel) x floor mean. Returns (first, lasting) indices or None."""
    above = (d_ab > fm + k * fs) & (d_ab > (1 + rel) * fm)
    n = len(d_ab)
    first = next((i for i in range(n - consecutive + 1) if above[i:i + consecutive].all()), None)
    lasting = None
    for i in range(n - 1, -1, -1):
        if not above[i]:
            break
        lasting = i
    if lasting is not None and lasting > n - consecutive:
        lasting = None
    return first, lasting


def _jsonable(c):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}


def bucket_analysis(runs, opts, seeds, grid, layers, lambdas, min_n=128):
    """H3: distances restricted to token positions whose *target* is in each frequency bucket,
    at the last common matched-loss level, for each optimizer pair and for the seed floor."""
    r0 = next(iter(runs[opts[0]].values()))
    names = r0["bucket_names"]
    l_star = grid[-1]
    out = {"loss": float(l_star), "bucket_names": names, "n": [], "floor": {}, "pair": {}}
    subsets = []
    for b in range(len(names)):
        idx = np.nonzero(r0["buckets"] == b)[0]
        out["n"].append(int(len(idx)))
        subsets.append(idx if len(idx) >= min_n else None)
    rng = np.random.default_rng(0)
    m = min(len(s) for s in subsets if s is not None)
    out["n_equalized"] = int(m)
    all_eq = np.sort(rng.choice(len(r0["buckets"]), m, replace=False))  # all tokens, same n as smallest bucket

    def at(r):
        i = match(r["loss"], l_star)
        return i if i is not None else first_reach(r["loss"], l_star)

    def one(ra, rb):
        row = []
        for s in subsets + [all_eq]:
            if s is None:
                row.append(np.full((len(layers), len(metric_names(lambdas))), np.nan))
            else:
                row.append(dist_all(ra, at(ra), rb, at(rb), layers, lambdas, subset=s))
        return np.stack(row)  # [n_buckets + 1, L, M]; last row = all tokens at equalized n

    for o in opts:
        out["floor"][o] = [one(runs[o][a], runs[o][b]).tolist() for a, b in itertools.combinations(seeds, 2)]
    for a, b in itertools.combinations(opts, 2):
        out["pair"][f"{a}-{b}"] = [one(runs[a][s], runs[b][s]).tolist() for s in seeds]
    return out


def embedding(runs, layer, lam, every=3):
    """All-pairs GULP between (every k-th) checkpoints of every run, then classical MDS."""
    items = [(o, s, i) for o, d in runs.items() for s, r in d.items()
             for i in range(0, len(r["steps"]), every)]
    reps = [Rep(np.asarray(runs[o][s]["reps"][i, layer], np.float32), device=DEVICE,
                store_dtype=torch.float32) for o, s, i in items]
    n = len(reps)
    D = np.zeros((n, n))
    for p in range(n):
        for q in range(p + 1, n):
            D[p, q] = D[q, p] = gulp_only(reps[p], reps[q], lam)
    Z, ev = classical_mds(D)
    return {"layer": layer, "lambda": lam, "items": [[o, int(s), runs[o][s]["steps"][i], runs[o][s]["loss"][i]]
                                                     for o, s, i in items],
            "coords": Z.tolist(), "explained": ev}


def analyze(runs, lambdas=DEFAULT_LAMBDAS, n_grid=60, layers=None, main="gulp_0.1",
            emb_every=3, emb_layers=None):
    opts = list(runs)
    seeds = sorted(next(iter(runs.values())))
    r0 = next(iter(runs[opts[0]].values()))
    names = r0["layers"]
    layers = list(range(len(names))) if layers is None else layers
    mnames = metric_names(lambdas)
    all_runs = [r for d in runs.values() for r in d.values()]
    grid = loss_grid(all_runs, n_grid)
    res = {"layers": [names[l] for l in layers], "metrics": mnames, "lambdas": list(lambdas), "main": main,
           "grid": grid.tolist(), "opts": opts, "seeds": seeds, "n_tok": int(r0["reps"].shape[2]),
           "d": int(r0["reps"].shape[3]), "match_tol": MATCH_TOL, "floor": {}, "pair": {}}
    t0 = time.time()
    floor_loss = {}
    for o in opts:
        st, ml = [], []
        for a, b in itertools.combinations(seeds, 2):
            st.append(matched_step(runs[o][a], runs[o][b], layers, lambdas))
            ml.append(matched_loss(runs[o][a], runs[o][b], grid, layers, lambdas, len(mnames)))
        floor_loss[o] = ml
        res["floor"][o] = {"step": [_jsonable(c) for c in st], "loss": [_jsonable(c) for c in ml]}
        print(f"floor {o} done ({time.time() - t0:.0f}s)", flush=True)
    for a, b in itertools.combinations(opts, 2):
        st = [matched_step(runs[a][s], runs[b][s], layers, lambdas) for s in seeds]
        ml = [matched_loss(runs[a][s], runs[b][s], grid, layers, lambdas, len(mnames)) for s in seeds]
        d_ab = np.nanmean(np.stack([c["D"] for c in ml]), 0)  # [G, L, M]
        fl = np.stack([c["D"] for o in (a, b) for c in floor_loss[o]])
        fm, fs = np.nanmean(fl, 0), np.nanstd(fl, 0, ddof=1)
        ons = {}
        for li, ln in enumerate(res["layers"]):
            ons[ln] = {}
            for mi, mn in enumerate(mnames):
                f, last = onset(d_ab[:, li, mi], fm[:, li, mi], fs[:, li, mi])
                ons[ln][mn] = {"first": None if f is None else float(grid[f]),
                               "lasting": None if last is None else float(grid[last])}
        res["pair"][f"{a}-{b}"] = {"step": [_jsonable(c) for c in st], "loss": [_jsonable(c) for c in ml],
                                   "onset_loss": ons}
        print(f"pair {a}-{b} done ({time.time() - t0:.0f}s)", flush=True)
    lam_main = float(main.split("_")[1]) if main.startswith("gulp_") else 1e-2
    res["buckets"] = bucket_analysis(runs, opts, seeds, grid, layers, lambdas)
    print(f"buckets done ({time.time() - t0:.0f}s)", flush=True)
    emb_layers = [len(names) - 1] if emb_layers is None else emb_layers
    res["embedding"] = [embedding(runs, l, lam_main, emb_every) for l in emb_layers]
    print(f"embedding done ({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--main", default="gulp_0.1", help="headline metric for figures and onsets")
    ap.add_argument("--n_grid", type=int, default=60)
    ap.add_argument("--emb_every", type=int, default=3, help="checkpoint stride for the MDS embedding")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.runs)
    print({o: sorted(d) for o, d in runs.items()}, "device", DEVICE, flush=True)
    res = analyze(runs, n_grid=a.n_grid, main=a.main, emb_every=a.emb_every)
    with open(os.path.join(a.out, "gulp_analysis.json"), "w") as f:
        json.dump(res, f)
    print("wrote", os.path.join(a.out, "gulp_analysis.json"))
