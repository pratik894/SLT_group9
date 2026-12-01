"""Figures G1-G7 for the representation (GULP) comparison, plus gulp_summary.json.

G1  headline metric vs matched step, one panel per layer (pairs vs seed floor)
G2  headline metric vs matched loss, one panel per layer (pairs vs seed floor)
G3  layer x loss heat map of the floor-normalized gap (D_AB - floor mean) / floor sd, per pair
G4  resolution sweep: D_AB / floor at the final matched loss for every GULP lambda and CCA/CKA/Procrustes
G5  all metrics along training at the last layer, as D_AB / floor
G6  MDS embedding of every run's checkpoints by GULP distance (the analog of F6)
G7  token-frequency buckets (H3): D_AB / floor restricted to tokens whose target is in each bucket
Run: python3 -m p46.figures_gulp --analysis figures_gulp/gulp_analysis.json --out figures_gulp
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .figures import COL, NAME, PAIR_COL, pname


def _pcol(p):
    return PAIR_COL.get(p, None)


def _curves(cs):
    return np.stack([np.array(c["D"], dtype=float) for c in cs])  # [n_curves, P, L, M]


def _mean_sd(a):
    return np.nanmean(a, 0), (np.nanstd(a, 0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1:]))


def _floor(res, kind, pair=None):
    opts = pair.split("-") if pair else res["opts"]
    return np.concatenate([_curves(res["floor"][o][kind]) for o in opts])


def fig_layers(res, kind, out, title):
    mi = res["metrics"].index(res["main"])
    L = len(res["layers"])
    fig, axes = plt.subplots(1, L, figsize=(3.2 * L, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for li, ax in enumerate(axes):
        for o in res["opts"]:
            c = _curves(res["floor"][o][kind])
            x = np.array(res["floor"][o][kind][0]["x"], float)
            m, s = _mean_sd(c[:, :, li, mi])
            if kind == "step":
                x = np.maximum(x, 1)
            ax.plot(x, m, color=COL.get(o), ls="--", lw=1, label=f"floor {NAME.get(o, o)}")
            ax.fill_between(x, m - 2 * s, m + 2 * s, color=COL.get(o), alpha=0.12)
        for p, d in res["pair"].items():
            c = _curves(d[kind])
            x = np.array(d[kind][0]["x"], float)
            if kind == "step":
                x = np.maximum(x, 1)
            m, s = _mean_sd(c[:, :, li, mi])
            ax.plot(x, m, color=_pcol(p), lw=2, label=pname(p))
            ax.fill_between(x, m - s, m + s, color=_pcol(p), alpha=0.25)
        if kind == "step":
            ax.set_xscale("log")
            ax.set_xlabel("step")
        else:
            ax.invert_xaxis()
            ax.set_xlabel("matched held-out loss")
        ax.set_title(res["layers"][li], fontsize=9)
    axes[0].set_ylabel(res["main"].replace("gulp_", "GULP d, lambda="))
    axes[-1].legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_heat(res, out):
    mi = res["metrics"].index(res["main"])
    pairs = list(res["pair"])
    grid = np.array(res["grid"])
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, pairs):
        dab, _ = _mean_sd(_curves(res["pair"][p]["loss"]))
        fm, fs = _mean_sd(_floor(res, "loss", p))
        z = (dab[:, :, mi] - fm[:, :, mi]) / np.maximum(fs[:, :, mi], 1e-12)
        im = ax.imshow(z.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-6, vmax=6,
                       extent=[grid[0], grid[-1], -0.5, len(res["layers"]) - 0.5])
        ax.set_yticks(range(len(res["layers"])))
        ax.set_yticklabels(res["layers"], fontsize=7)
        ax.set_xlabel("matched held-out loss")
        ax.set_title(pname(p), fontsize=9)
    fig.colorbar(im, ax=axes.tolist(), label="(D_AB - floor) / floor sd")
    fig.suptitle(f"G3. Where and when the gap opens ({res['main']})", fontsize=10, y=1.04)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def ratio_at(res, p, gi, kind="loss"):
    dab, _ = _mean_sd(_curves(res["pair"][p][kind]))
    fm, _ = _mean_sd(_floor(res, kind, p))
    return dab[gi] / np.maximum(fm[gi], 1e-12)  # [L, M]


def fig_sweep(res, out):
    layers = res["layers"]
    show = sorted({len(layers) // 2, len(layers) - 1})
    fig, axes = plt.subplots(1, len(show), figsize=(5.5 * len(show), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    M = res["metrics"]
    xs = np.arange(len(M))
    w = 0.8 / len(res["pair"])
    for ax, li in zip(axes, show):
        for k, p in enumerate(res["pair"]):
            ax.bar(xs + (k - 1) * w, ratio_at(res, p, -1)[li], w, color=_pcol(p), label=pname(p))
        ax.axhline(1, color="k", lw=0.8, ls=":")
        ax.set_xticks(xs)
        ax.set_xticklabels([m.replace("gulp_", "GULP ") for m in M], rotation=45, fontsize=7, ha="right")
        ax.set_title(f"layer {layers[li]}, final matched loss {res['grid'][-1]:.3f}", fontsize=9)
    axes[0].set_ylabel("D_AB / seed floor")
    axes[-1].legend(fontsize=7)
    fig.suptitle("G4. Gap relative to the noise floor across GULP lambda and baselines", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_metrics(res, out):
    li = len(res["layers"]) - 1
    pairs = list(res["pair"])
    grid = np.array(res["grid"])
    show = [m for m in res["metrics"] if m in ("gulp_0.0001", "gulp_0.01", "gulp_1", "cca", "cka", "procrustes")]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, pairs):
        dab, _ = _mean_sd(_curves(res["pair"][p]["loss"]))
        fm, _ = _mean_sd(_floor(res, "loss", p))
        for k, m in enumerate(show):
            mi = res["metrics"].index(m)
            ax.plot(grid, dab[:, li, mi] / np.maximum(fm[:, li, mi], 1e-12), color=cmap(k / max(1, len(show) - 1)),
                    lw=2 if m == res["main"] else 1, label=m.replace("gulp_", "GULP "))
        ax.axhline(1, color="k", lw=0.8, ls=":")
        ax.invert_xaxis()
        ax.set_xlabel("matched held-out loss")
        ax.set_title(pname(p), fontsize=9)
    axes[0].set_ylabel(f"D_AB / floor, layer {res['layers'][li]}")
    axes[-1].legend(fontsize=6)
    fig.suptitle("G5. Do the metrics agree on when the optimizers separate?", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_embedding(res, out):
    embs = res["embedding"]
    fig, axes = plt.subplots(1, len(embs), figsize=(5.5 * len(embs), 4.5))
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, embs):
        Z = np.array(e["coords"])
        items = e["items"]
        runs = sorted({(o, s) for o, s, _, _ in items})
        for o, s in runs:
            idx = [k for k, it in enumerate(items) if it[0] == o and it[1] == s]
            ax.plot(Z[idx, 0], Z[idx, 1], "-o", ms=2.5, lw=0.8, color=COL.get(o), alpha=0.8,
                    label=NAME.get(o, o) if s == min(t[1] for t in runs if t[0] == o) else None)
            ax.plot(Z[idx[-1], 0], Z[idx[-1], 1], "*", ms=9, color=COL.get(o))
        ax.plot(Z[0, 0], Z[0, 1], "ks", ms=6, label="init")
        ax.set_title(f"layer {res['layers'][e['layer']] if e['layer'] < len(res['layers']) else e['layer']}, "
                     f"lambda={e['lambda']:g} (MDS {100 * sum(e['explained']):.0f}% var)", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("G6. Training trajectories in GULP space (star = final checkpoint)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_buckets(res, out):
    b = res["buckets"]
    mi = res["metrics"].index(res["main"])
    li = len(res["layers"]) - 1
    labels = [f"{n}\n(n={c})" for n, c in zip(b["bucket_names"], b["n"])] + [f"all tokens\n(n={b['n_equalized']})"]
    xs = np.arange(len(labels))
    w = 0.8 / len(b["pair"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, (p, cs) in enumerate(b["pair"].items()):
        dab = np.nanmean(np.array(cs, float), 0)[:, li, mi]
        fl = np.concatenate([np.array(b["floor"][o], float) for o in p.split("-")])
        fm = np.nanmean(fl, 0)[:, li, mi]
        ax.bar(xs + (k - 1) * w, dab / np.maximum(fm, 1e-12), w, color=_pcol(p), label=pname(p))
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("frequency of the target token in training data")
    ax.set_ylabel(f"D_AB / floor ({res['main']}, {res['layers'][li]})")
    ax.set_title(f"G7. Gap by target-token frequency at matched loss {b['loss']:.3f}", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def summary(res):
    s = {"main": res["main"], "n_tok": res["n_tok"], "d": res["d"], "final_matched_loss": res["grid"][-1],
         "onset_loss": {}, "final_ratio_to_floor": {}}
    for p, d in res["pair"].items():
        s["onset_loss"][p] = {ln: d["onset_loss"][ln][res["main"]] for ln in res["layers"]}
        r = ratio_at(res, p, -1)
        s["final_ratio_to_floor"][p] = {ln: dict(zip(res["metrics"], np.round(r[li], 3).tolist()))
                                        for li, ln in enumerate(res["layers"])}
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.analysis) as f:
        res = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    j = lambda n: os.path.join(a.out, n)
    fig_layers(res, "step", j("G1_gulp_vs_step.png"), f"G1. {res['main']} between optimizers vs step, by layer")
    fig_layers(res, "loss", j("G2_gulp_vs_matched_loss.png"), f"G2. {res['main']} at matched loss, by layer")
    fig_heat(res, j("G3_layer_loss_heatmap.png"))
    fig_sweep(res, j("G4_lambda_sweep_baselines.png"))
    fig_metrics(res, j("G5_metric_agreement.png"))
    fig_embedding(res, j("G6_gulp_embedding.png"))
    fig_buckets(res, j("G7_frequency_buckets.png"))
    with open(j("gulp_summary.json"), "w") as f:
        json.dump(summary(res), f, indent=1)
    print("figures in", a.out)
