"""Figure F4c and summary for the optimizer-switching experiment (cnn_switch.py, and switch.py
for the other architectures).

Two destinations are compared in function space, by the mean JS divergence of their
test-set predictions, and in weight space, by the loss barrier on the line between them.
Every pair of runs that switched at the same loss falls into one category, according to
whether the two runs differ in start optimizer and in finish optimizer. Only pairs with
different data-order seeds are used, so that all categories share the same seed noise.
"""
import argparse
import itertools
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .basin_fig import ARCH_NAME
from .compare import js_top1

INIT_LOSS = math.log(10)  # loss at initialization: a switch here leaves only a finish optimizer
# (start differs, finish differs) -> label, color
SERIES = {
    (True, False): ("start optimizer differs", "#2a78d6"),
    (False, True): ("finish optimizer differs", "#eb6834"),
    (True, True): ("both differ", "#1baf7a"),
    (False, False): ("neither differs (seed noise)", "#898781"),
}


def conditions(runs, switch, end_loss):
    """(start, finish, seed, index) for every run that switched at loss `switch`.

    The unswitched runs stand in at both ends of the switch axis: switching at
    initialization leaves only a finish optimizer, and at the end loss only a start optimizer."""
    if switch == INIT_LOSS:
        return [(None, r["finish"], r["seed"], i) for i, r in enumerate(runs) if r["switch"] == end_loss]
    if switch == end_loss:
        return [(r["start"], None, r["seed"], i) for i, r in enumerate(runs) if r["switch"] == end_loss]
    return [(r["start"], r["finish"], r["seed"], i) for i, r in enumerate(runs) if r["switch"] == switch]


def by_category(conds, distance):
    """distance(i, j) of all pairs of runs with different seeds, keyed by
    (start differs, finish differs)."""
    out = defaultdict(list)
    for (start_a, finish_a, seed_a, i), (start_b, finish_b, seed_b, j) in itertools.combinations(conds, 2):
        if seed_a != seed_b:
            out[start_a != start_b, finish_a != finish_b].append(distance(i, j))
    return out


def figure(metrics, switches, title, out):
    """metrics: {y label: {switch: {category: distances}}}. One panel per metric."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(9.5, 3.8))
    for ax, (ylabel, values) in zip(axes, metrics.items()):
        for cat, (label, color) in SERIES.items():
            x = [s for s in switches if cat in values[s]]
            mean = np.array([np.mean(values[s][cat]) for s in x])
            sd = np.array([np.std(values[s][cat]) for s in x])
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            ax.plot(x, mean, color=color, lw=2, marker="o", ms=5, label=label, ls="-" if any(cat) else "--")
        ax.set_xlabel("train loss at the switch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(switches, [f"{s:.1f}" for s in switches])
        ax.invert_xaxis()  # training runs from left to right
        ax.set_ylim(bottom=0)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/cnn_switch")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--name", default="cnn", choices=list(ARCH_NAME),
                    help="architecture, for the title and the names of the outputs")
    a = ap.parse_args()

    with open(os.path.join(a.runs, "runs.json")) as f:
        runs = json.load(f)
    logp = np.load(os.path.join(a.runs, "final_logp.npy"), mmap_mode="r")
    barrier = np.load(os.path.join(a.runs, "barrier.npy"))
    end_loss = min(r["switch"] for r in runs)  # the unswitched runs
    switches = sorted({INIT_LOSS} | {r["switch"] for r in runs}, reverse=True)
    conds = {s: conditions(runs, s, end_loss) for s in switches}
    metrics = {
        "JS divergence of final models (nats)":
            {s: by_category(conds[s], lambda i, j: js_top1(logp[i], logp[j])[0]) for s in switches},
        "loss barrier between final weights (nats)":
            {s: by_category(conds[s], lambda i, j: barrier[i, j]) for s in switches},
    }
    figure(metrics, switches, f"F4c. {ARCH_NAME[a.name]} switching at matched loss: what moves the destination?",
           os.path.join(a.out, f"F4c_{a.name}_switch.png"))

    final = defaultdict(list)  # final metrics of each (start, finish, switch), over seeds
    for r in runs:
        final[f"{r['start']}->{r['finish']}@{r['switch']}"].append(
            [r["steps"], r["train_loss"], r["test_loss"], r["test_acc"]])
    summary = {
        ylabel: {f"{s:.2f}": {SERIES[cat][0]: {"mean": np.mean(v), "sd": np.std(v), "n_pairs": len(v)}
                              for cat, v in values[s].items()} for s in switches}
        for ylabel, values in metrics.items()
    }
    summary["final"] = {k: dict(zip(("steps", "train_loss", "test_loss", "test_acc"), np.mean(v, axis=0)))
                        for k, v in final.items()}
    with open(os.path.join(a.out, f"{a.name}_switch_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for ylabel, values in metrics.items():
        print(ylabel)
        for s in switches:
            print(f"  switch {s:.2f}: " + ", ".join(f"{SERIES[c][0]} {np.mean(v):.4f}" for c, v in values[s].items()))


if __name__ == "__main__":
    main()
