"""Summary table (A1) of the alternating-optimizer experiment (alternate.py), as a figure and,
printed, as Markdown.

One row per schedule and one pair of columns per condition: the number of steps to the end
loss and the test loss there, averaged over the runs that reached it (three data orders, and
for two different optimizers both orders of their turns). Like the figures of
basin_highlights.py, it is also saved without its title and subtitle, as *_cropped.png."""
import argparse
import itertools
import json
import os
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .basin_fig import OPT
from .basin_highlights import GRAY, INK, finish

FAILED = "#f9dfd3"  # background of a cell in which not every run reached the end loss
RULE = "#d3d1cb"
VARIANTS = {"": "Stale states", "_see_all": "States that see every step"}
LR_SCALES = (1, 0.25)
NAME = {opt: name for opt, (name, _, _) in OPT.items()}
GROUPS = {
    "One optimizer alone": {NAME[a]: (a,) for a in OPT},
    "Taking turns with a copy of itself": {NAME[a]: (a, a) for a in OPT},
    "Two different optimizers taking turns": {f"{NAME[a]} and {NAME[b]}": (a, b)
                                              for a, b in itertools.combinations(OPT, 2)},
}


def load(results):
    """{(variant, LR scale): {schedule: (steps, test loss, runs that reached the end loss, runs)}},
    with steps and test loss None if no run reached it."""
    table = {}
    for variant, scale in itertools.product(VARIANTS, LR_SCALES):
        with open(os.path.join(results, f"cnn_lr{scale:g}{variant}.json")) as f:
            runs = json.load(f)["runs"]
        table[variant, scale] = column = {}
        for schedule in itertools.chain.from_iterable(group.values() for group in GROUPS.values()):
            mine = [r for r in runs if sorted(r["schedule"]) == sorted(schedule)]
            reached = [r for r in mine if r["steps"] is not None]
            means = [fmean(r[key] for r in reached) if reached else None for key in ("steps", "test_loss")]
            column[schedule] = (*means, len(reached), len(mine))
    return table


def markdown(table):
    print("| Schedule | " + " | ".join(f"{name}, {scale:g}x LR" for name, scale in
                                       itertools.product(VARIANTS.values(), LR_SCALES)) + " |")
    print("| --- |" + " --- |" * len(table))
    for group, rows in GROUPS.items():
        print(f"| **{group}** |" + " |" * len(table))
        for label, schedule in rows.items():
            cells = []
            for steps, test_loss, reached, runs in (column[schedule] for column in table.values()):
                cell = "never" if not reached else f"{steps:,.0f} / {test_loss:.2f}"
                cells.append(cell if reached in (0, runs) else f"{cell} ({reached} of {runs} runs)")
            print(f"| {label} | " + " | ".join(cells) + " |")


def figure(table, title, subtitle, out):
    n_lines = sum(1 + len(rows) for rows in GROUPS.values())
    fig, ax = plt.subplots(figsize=(11.5, 0.27 * (n_lines + 3) + 1.3))
    ax.set_axis_off()
    left, width = 0.27, (1 - 0.27) / len(table)  # of the first condition, and of every condition
    ax.set_xlim(0, 1)
    ax.set_ylim(n_lines + 0.2, -3.2)  # one unit per line, downwards; three lines of header above 0
    text = dict(va="center", fontsize=9.5, color=INK)

    for i, name in enumerate(VARIANTS.values()):
        x = left + 2 * i * width
        ax.text(x + width, -2.6, name, ha="center", fontweight="bold", **text)
        ax.plot([x + 0.01, x + 2 * width - 0.01], [-2.1, -2.1], color=RULE, lw=0.8)
    for i, (_, scale) in enumerate(table):
        x = left + i * width
        ax.text(x + width / 2, -1.6, f"{scale:g}x LR", ha="center", **text)
        ax.text(x + 0.46 * width, -0.6, "steps", ha="right", **text | {"color": GRAY})
        ax.text(x + 0.9 * width, -0.6, "test loss", ha="right", **text | {"color": GRAY})
    ax.axhline(0, color=INK, lw=0.8)

    y = 0.5
    for group, rows in GROUPS.items():
        ax.text(0, y, group, fontweight="bold", **text)
        y += 1
        for label, schedule in rows.items():
            ax.text(0.015, y, label, **text)
            for i, column in enumerate(table.values()):
                steps, test_loss, reached, runs = column[schedule]
                x = left + i * width
                if reached < runs:  # the mean over the few runs that got there would say little
                    ax.add_patch(plt.Rectangle((x + 0.008, y - 0.46), width - 0.016, 0.92, color=FAILED, lw=0))
                    ax.text(x + width / 2, y, f"{reached} of {runs} runs" if reached else "never", ha="center", **text)
                else:
                    ax.text(x + 0.46 * width, y, f"{steps:,.0f}", ha="right", **text)
                    ax.text(x + 0.9 * width, y, f"{test_loss:.2f}", ha="right", **text)
            y += 1
        ax.axhline(y - 0.5, color=RULE, lw=0.8)
    finish(fig, title, subtitle, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/alternate")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    table = load(a.results)
    markdown(table)
    figure(table, "A1. Two optimizers taking turns: with stale states most mixes fail, with current states all train",
           "CNN on CIFAR-10, one step each. Steps to train loss 0.5 and the test loss there, mean over three data "
           "orders (and both orders of the turns).\nShaded: not every run got there within 20,000 steps. "
           "1x LR: SGD 0.03, Adam 3e-3, Lion 3e-4, Muon 1e-2.\nStale: each optimizer keeps the state of its own "
           "last turn and never sees the gradients of the other's steps.", os.path.join(a.out, "A1_alternating.png"))


if __name__ == "__main__":
    main()
