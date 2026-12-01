"""Figures F0 (loss curves), F1, F2, F3, F6 and top-1 agreement, plus summary.json."""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare import analyze, load_run, summarize, trajectory_embedding

COL = {"sgd": "#1f77b4", "adamw": "#d62728", "lion": "#2ca02c"}
NAME = {"sgd": "SGD+mom", "adamw": "AdamW", "lion": "Lion"}
PAIR_COL = {"sgd-adamw": "#9467bd", "sgd-lion": "#17becf", "adamw-lion": "#ff7f0e"}


def pname(p):
    a, b = p.split("-")
    return f"{NAME[a]} vs {NAME[b]}"


def fig_losses(runs, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for o, d in runs.items():
        for k, (s, r) in enumerate(sorted(d.items())):
            ax.plot(np.maximum(r["steps"], 1), r["loss"], color=COL[o], alpha=0.8,
                    label=NAME[o] if k == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("held-out loss (nats)")
    n_seeds = len(next(iter(runs.values())))
    ax.set_title(f"F0. Tuned loss curves ({n_seeds} data-order seeds each)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_f1(res, out, col=1, ylabel="JS divergence (nats)", title="F1. $D_{AB}$ vs step"):
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in res["opts"]:
        c = [np.array(x) for x in res["floor"][o]["step"]]
        m, s = summarize([x[:, col] for x in c])
        st = np.maximum(c[0][:, 0], 1)
        ax.fill_between(st, m - 2 * s, m + 2 * s, color=COL[o], alpha=0.15)
        ax.plot(st, m, color=COL[o], ls="--", lw=1, label=f"floor $D_{{AA'}}$ {NAME[o]}")
    for p, d in res["pair"].items():
        c = [np.array(x) for x in d["step"]]
        m, s = summarize([x[:, col] for x in c])
        st = np.maximum(c[0][:, 0], 1)
        ax.plot(st, m, color=PAIR_COL[p], lw=2, label=pname(p))
        ax.fill_between(st, m - s, m + s, color=PAIR_COL[p], alpha=0.25)
    ax.set_xscale("log")
    ax.set_xlabel("step (matched step)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_f2(res, out, col=1, ylabel="JS divergence (nats)",
           title="F2. $D_{AB}$ at matched held-out loss"):
    grid = np.array(res["grid"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in res["opts"]:
        m, s = summarize([np.array(x)[:, col] for x in res["floor"][o]["loss"]])
        ax.fill_between(grid, m - 2 * s, m + 2 * s, color=COL[o], alpha=0.15)
        ax.plot(grid, m, color=COL[o], ls="--", lw=1, label=f"floor $D_{{AA'}}$ {NAME[o]}")
    for p, d in res["pair"].items():
        m, s = summarize([np.array(x)[:, col] for x in d["loss"]])
        ax.plot(grid, m, color=PAIR_COL[p], lw=2, label=pname(p))
        ax.fill_between(grid, m - s, m + s, color=PAIR_COL[p], alpha=0.25)
        if col == 1:
            for kind, ls in (("first", ":"), ("lasting", "-.")):
                if d["onset"][kind]:
                    ax.axvline(d["onset"][kind]["loss"], color=PAIR_COL[p], ls=ls, lw=1.2)
    ax.invert_xaxis()
    ax.set_xlabel(r"held-out loss $\ell$ (training proceeds →)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if col == 1:
        ax.plot([], [], "k:", lw=1.2, label="first onset $\\ell^*$")
        ax.plot([], [], "k-.", lw=1.2, label="lasting onset")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_f3(runs, res, out, momentum=0.9, beta1=0.9):
    """Sharpness (median over seeds, shaded min-max) against the stability threshold,
    with the onset steps t* of each pair involving that optimizer."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    onset_steps = {o: [] for o in runs}
    for p, d in res["pair"].items():
        for kind, ls in (("first", ":"), ("lasting", "-.")):
            if d["onset"][kind]:
                for o in p.split("-"):
                    onset_steps[o].append((p, kind, ls, np.median(d["onset"][kind]["step_" + o])))
    for ax, o in zip(axes, ["sgd", "adamw", "lion"]):
        if o not in runs:
            continue
        rs = list(runs[o].values())
        st = np.maximum(np.array(rs[0]["steps"]), 1)
        lr = np.array(rs[0]["lr"])
        key = "pre_sharp" if o == "adamw" else "sharp"
        S = np.array([r[key] for r in rs], dtype=float)
        ax.plot(st, np.median(S, 0), color=COL[o], marker=".",
                label=r"$\lambda_{max}(P^{-1}H)$" if o == "adamw" else r"$\lambda_{max}(H)$")
        ax.fill_between(st, S.min(0), S.max(0), color=COL[o], alpha=0.2)
        if o == "adamw":
            H = np.array([r["sharp"] for r in rs], dtype=float)
            ax.plot(st, np.median(H, 0), color="gray", marker=".", lw=1, label=r"$\lambda_{max}(H)$")
            ax.plot(st, (2 + 2 * beta1) / ((1 - beta1) * lr), "k--", label=r"$38/\eta_t$")
        elif o == "sgd":
            ax.plot(st, (2 + 2 * momentum) / lr, "k--", label=r"$(2+2\beta)/\eta_t = 3.8/\eta_t$")
            ax.plot(st, 2 / lr, "k:", label=r"$2/\eta_t$ (plan)")
        else:
            ax.text(0.03, 0.03, "no classical threshold for sign methods", transform=ax.transAxes, fontsize=8)
        for p, kind, ls, s in onset_steps[o]:
            ax.axvline(s, color=PAIR_COL[p], ls=ls, lw=1.5, label=f"{kind} onset ({pname(p)})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title(NAME[o])
        ax.legend(fontsize=6.5)
    n_seeds = len(next(iter(runs.values())))
    axes[0].set_ylabel("sharpness (fixed batch of 16 training sequences)")
    fig.suptitle(f"F3. Sharpness vs stability thresholds (median of {n_seeds} seeds, shaded min-max); onset steps marked")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_f6(runs, out):
    flat = [(o, s, r) for o, d in runs.items() for s, r in sorted(d.items())]
    Z, idx, ev = trajectory_embedding([r for _, _, r in flat])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for k, (o, s, r) in enumerate(flat):
        pts = np.array([Z[j] for j, (kk, _) in enumerate(idx) if kk == k])
        ax.plot(pts[:, 0], pts[:, 1], color=COL[o], alpha=0.7, lw=1,
                marker="o", ms=2, label=NAME[o] if s == min(runs[o]) else None)
        ax.plot(*pts[-1], marker="*", ms=10, color=COL[o])
    ax.plot(*Z[0], "ko", ms=6, label="init (shared)")
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)")
    ax.set_title("F6. Trajectories in prediction space")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/main")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--opts", default="sgd,adamw,lion")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    runs = {o: {s: load_run(os.path.join(a.runs, f"{o}_s{s}")) for s in seeds} for o in a.opts.split(",")}
    res = analyze(runs)
    with open(os.path.join(a.out, "analysis.json"), "w") as f:
        json.dump(res, f)
    fig_losses(runs, os.path.join(a.out, "F0_loss_curves.png"))
    fig_f1(res, os.path.join(a.out, "F1_js_vs_step.png"))
    fig_f2(res, os.path.join(a.out, "F2_js_vs_matched_loss.png"))
    fig_f1(res, os.path.join(a.out, "F1b_top1_vs_step.png"), col=2, ylabel="top-1 agreement",
           title="F1b. Top-1 agreement vs step")
    fig_f2(res, os.path.join(a.out, "F2b_top1_vs_matched_loss.png"), col=2, ylabel="top-1 agreement",
           title="F2b. Top-1 agreement at matched loss")
    if all(len(r["sharp"]) for d in runs.values() for r in d.values()):
        fig_f3(runs, res, os.path.join(a.out, "F3_sharpness.png"))
    fig_f6(runs, os.path.join(a.out, "F6_prediction_space_pca.png"))
    summary = {"onsets": {p: d["onset"] for p, d in res["pair"].items()},
               "final_loss": {o: {s: r["loss"][-1] for s, r in d.items()} for o, d in runs.items()},
               "loss_grid": [res["grid"][0], res["grid"][-1]]}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
