"""Two summary figures (S1, S2) of the CNN optimizer-switching experiment (cnn_switch.py), drawn
from its stored outputs: figures/cnn_switch_summary.json and results/cnn_switch/runs.json."""
import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .basin_fig import OPT, style
from .basin_highlights import GRAY, finish

INIT_LOSS = math.log(10)
# pairs of destinations by what differs between them: label in the summary -> label, color, line style
CATEGORIES = {
    "start optimizer differs": ("only the start optimizer differs", "#2a78d6", "-"),
    "finish optimizer differs": ("only the finish optimizer differs", "#eb6834", "-"),
    "neither differs (seed noise)": ("neither differs (data order only)", GRAY, "--"),
}


def switch_axis(ax, switches, end_loss):
    """Train loss at the switch, with training running from left to right."""
    names = {INIT_LOSS: "init", end_loss: "end"}
    ax.set_xticks(switches, [f"{s:.1f}\n{names[s]}" if s in names else f"{s:.1f}" for s in switches])
    ax.set_xlim(max(switches) + 0.08, min(switches) - 0.08)
    ax.set_xlabel("train loss at which the optimizer is switched")


def fig_basin(summary, end_loss, out):
    """Barrier and JS divergence between two destinations that switched at the same loss,
    by which of their two optimizers differs."""
    metrics = {"loss barrier between final weights (nats)": "Weights: loss barrier (nats)",
               "JS divergence of final models (nats)": "Function: JS of test predictions (nats)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, (key, title) in zip(axes, metrics.items()):
        switches = sorted((float(s) for s in summary[key]), reverse=True)
        switches[0], switches[-1] = INIT_LOSS, end_loss  # stored rounded to two decimals
        by_switch = list(summary[key].values())
        for category, (label, color, ls) in CATEGORIES.items():
            points = [(s, v[category]["mean"]) for s, v in zip(switches, by_switch) if category in v]
            ax.plot(*zip(*points), color=color, ls=ls, lw=2, marker="o", ms=5, label=label)
        switch_axis(ax, switches, end_loss)
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    finish(fig, "S1. The start optimizer fixes the basin early; a late change of finisher barely moves it",
           "Pairs of runs that switch optimizer at the same train loss and stop at loss 0.5, five data orders.\n"
           "Left: a different finisher matters less the later it takes over. Right: predictions barely differ "
           "beyond data-order noise.", out)


def fig_test_loss(runs, end_loss, out):
    """Test loss at the end loss against the switch loss: one panel per start optimizer, one
    line per finish optimizer. The unswitched runs are the points at both ends."""
    test = defaultdict(list)  # (start, finish, switch) -> test losses over seeds
    for r in runs:
        test[r["start"], r["finish"], r["switch"]].append(r["test_loss"])
    alone = {opt: np.mean(test[opt, opt, end_loss]) for opt in OPT}
    switches = sorted({INIT_LOSS} | {r["switch"] for r in runs}, reverse=True)

    fig, axes = plt.subplots(1, len(OPT), figsize=(3.6 * len(OPT), 4.4), sharey=True)
    for ax, start in zip(axes, OPT):
        for finisher, (name, color, marker) in OPT.items():
            # switching at the init leaves only the finisher, and at the end loss only the starter
            y = [alone[finisher]] + [np.mean(test[start, finisher, s]) for s in switches[1:-1]] + [alone[start]]
            ax.plot(switches, y, color=color, marker=marker, ms=4.5, lw=1.8, label=f"finished by {name}")
        switch_axis(ax, switches, end_loss)
        ax.set_title(f"Started by {OPT[start][0]}", loc="left", fontsize=10, fontweight="bold")
        style(ax)
    axes[0].set_ylabel("test loss at train loss 0.5")
    axes[0].legend(fontsize=8, frameon=False, loc="center left")
    finish(fig, "S2. Finishing with Adam costs about 0.06 of test loss, whoever started and however late it takes over",
           "Every run stops at train loss 0.5; mean of five data orders. Lines meet at the right, where no switch "
           "happens.\nThe other three finishers stay within about 0.03 of each other, except Muon taking over "
           "late from Adam or Lion.", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/cnn_switch/runs.json")
    ap.add_argument("--summary", default="figures/cnn_switch_summary.json")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    with open(a.runs) as f:
        runs = json.load(f)
    with open(a.summary) as f:
        summary = json.load(f)
    end_loss = min(r["switch"] for r in runs)  # the unswitched runs
    fig_basin(summary, end_loss, os.path.join(a.out, "S1_switch_basin.png"))
    fig_test_loss(runs, end_loss, os.path.join(a.out, "S2_switch_test_loss.png"))


if __name__ == "__main__":
    main()
