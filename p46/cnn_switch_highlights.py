"""Two summary figures (S1, S2) of the optimizer-switching experiment (cnn_switch.py for the CNN,
switch.py for the other architectures), drawn from its stored outputs: the runs.json of every
architecture and the summaries that cnn_switch_fig.py writes."""
import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .basin_fig import ARCH_NAME, OPT, style
from .basin_highlights import GRAY, finish

INIT_LOSS = math.log(10)
# pairs of destinations by what differs between them: label in the summary -> label, color, line style
CATEGORIES = {
    "start optimizer differs": ("only the start optimizer differs", "#2a78d6", "-"),
    "finish optimizer differs": ("only the finish optimizer differs", "#eb6834", "-"),
    "neither differs (seed noise)": ("neither differs (data order only)", GRAY, "--"),
}
METRICS = {"loss barrier between final weights (nats)": "loss barrier between\nfinal weights (nats)",
           "JS divergence of final models (nats)": "JS divergence of\ntest predictions (nats)"}


def load(results, figures):
    """{architecture: (runs, summary)} for the architectures that have run the experiment."""
    out = {}
    for arch in ARCH_NAME:
        runs = os.path.join(results, "cnn_switch" if arch == "cnn" else f"switch/{arch}", "runs.json")
        summary = os.path.join(figures, f"{arch}_switch_summary.json")
        if os.path.exists(runs) and os.path.exists(summary):
            with open(runs) as f, open(summary) as g:
                out[arch] = json.load(f), json.load(g)
    return out


def switch_axis(ax, switches):
    """Train loss at the switch, evenly spaced, with training running from left to right. The first
    level is the loss at the initialization and the last the end loss, where nothing is switched."""
    labels = [f"{s:.1f}" for s in switches]
    labels[0], labels[-1] = labels[0] + "\ninit", labels[-1] + "\nend"
    ax.set_xticks(range(len(switches)), labels)


def switches_of(runs):
    return sorted({INIT_LOSS} | {r["switch"] for r in runs}, reverse=True)


def fig_basin(data, title, subtitle, out):
    """Columns: architectures. Rows: barrier and JS divergence between two destinations that
    switched at the same loss, by which of their two optimizers differs."""
    fig, axes = plt.subplots(2, len(data), figsize=(3.9 * len(data), 6.9), squeeze=False)
    for column, (arch, (runs, summary)) in zip(axes.T, data.items()):
        switches = switches_of(runs)
        for ax, key in zip(column, METRICS):
            by_switch = list(summary[key].values())  # in the order of `switches`
            for category, (label, color, ls) in CATEGORIES.items():
                points = [(i, v[category]["mean"]) for i, v in enumerate(by_switch) if category in v]
                ax.plot(*zip(*points), color=color, ls=ls, lw=2, marker="o", ms=5, label=label)
            switch_axis(ax, switches)
            ax.set_ylim(bottom=0)
            style(ax)
        column[0].set_title(ARCH_NAME[arch], loc="left", fontsize=10, fontweight="bold")
        column[1].set_xlabel("train loss at which the optimizer is switched")
    for ax, ylabel in zip(axes[:, 0], METRICS.values()):
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, title, subtitle, out)


def fig_test_loss(data, title, subtitle, out):
    """Rows: architectures. Columns: start optimizers. Test loss at the end loss against the
    switch loss, one line per finish optimizer. The unswitched runs are the points at both ends."""
    fig, axes = plt.subplots(len(data), len(OPT), figsize=(3.6 * len(OPT), 2.9 * len(data) + 0.9), squeeze=False,
                             sharey="row")
    for row, (arch, (runs, _)) in zip(axes, data.items()):
        test = defaultdict(list)  # (start, finish, switch) -> test losses over seeds
        for r in runs:
            test[r["start"], r["finish"], r["switch"]].append(r["test_loss"])
        switches = switches_of(runs)
        alone = {opt: np.mean(test[opt, opt, switches[-1]]) for opt in OPT}
        for ax, start in zip(row, OPT):
            for finisher, (name, color, marker) in OPT.items():
                # switching at the init leaves only the finisher, and at the end loss only the starter
                y = [alone[finisher]] + [np.mean(test[start, finisher, s]) for s in switches[1:-1]] + [alone[start]]
                ax.plot(y, color=color, marker=marker, ms=4.5, lw=1.8, label=f"finished by {name}")
            switch_axis(ax, switches)
            ax.set_title(f"{ARCH_NAME[arch]}, started by {OPT[start][0]}", loc="left", fontsize=10, fontweight="bold")
            style(ax)
        row[0].set_ylabel(f"test loss at train loss {switches[-1]}")
        low, high = row[0].get_ylim()  # at least 0.1 nats tall, so that a flat row is not blown up to its noise
        row[0].set_ylim((low + high) / 2 - max(high - low, 0.1) / 2, (low + high) / 2 + max(high - low, 0.1) / 2)
    for ax in axes[-1]:
        ax.set_xlabel("train loss at which the optimizer is switched")
    axes[0, -1].legend(fontsize=8, frameon=False, loc="upper right")
    finish(fig, title, subtitle, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures", help="where the summaries are, and the figures go")
    a = ap.parse_args()

    data = load(a.results, a.figures)
    setup = ("Every optimizer at half its fastest LR; five data orders (three for the ResNet); a finisher starts "
             "with new state and ramps its LR over 20 steps.")
    fig_basin(data, "S1. The start optimizer fixes the basin early; a late change of finisher leaves no trace",
              "Pairs of runs that switch optimizer at the same train loss and stop at the same end loss, by what "
              "differs between them.\n" + setup, os.path.join(a.figures, "S1_switch_basin.png"))
    fig_test_loss(data,
                  "S2. Starter and finisher move the test loss by at most 0.05, on the ViT and ResNet by under 0.02",
                  "Lines meet at the right, where no switch happens. On the CNN Muon gives the lowest test loss; on "
                  "the MLP finishing with Adam, or starting with Lion, costs about 0.02.\n" + setup,
                  os.path.join(a.figures, "S2_switch_test_loss.png"))


if __name__ == "__main__":
    main()
