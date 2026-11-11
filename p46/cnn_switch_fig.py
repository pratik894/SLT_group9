"""Figure F4c and summary for the CNN optimizer-switching experiment (cnn_switch.py).

Two final models are compared by the mean JS divergence of their test-set predictions.
Every pair of runs that switched at the same step falls into one category, according to
whether the two runs differ in start optimizer, in finish optimizer and in data-order seed.
"""
import argparse
import itertools
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare import js_top1

# (start differs, finish differs) -> label, color
SERIES = {
    (True, False): ("start optimizer differs", "#2a78d6"),
    (False, True): ("finish optimizer differs", "#eb6834"),
    (True, True): ("both differ", "#1baf7a"),
    (False, False): ("neither differs (seed noise)", "#898781"),
}


def conditions(runs, switch, steps):
    """(start, finish, seed, row of logp) for every run that switched at `switch`.

    The unswitched runs stand in at both ends of the switch axis: switching at step 0
    leaves only a finish optimizer, and switching at the last step only a start optimizer."""
    if switch == 0:
        return [(None, r["finish"], r["seed"], i) for i, r in enumerate(runs) if r["switch"] == steps]
    if switch == steps:
        return [(r["start"], None, r["seed"], i) for i, r in enumerate(runs) if r["switch"] == steps]
    return [(r["start"], r["finish"], r["seed"], i) for i, r in enumerate(runs) if r["switch"] == switch]


def js_by_category(conds, logp):
    """JS divergences of all pairs, keyed by (start differs, finish differs, seed differs)."""
    js = defaultdict(list)
    for (start_a, finish_a, seed_a, i), (start_b, finish_b, seed_b, j) in itertools.combinations(conds, 2):
        js[start_a != start_b, finish_a != finish_b, seed_a != seed_b].append(js_top1(logp[i], logp[j])[0])
    return js


def figure(js, switches, out):
    """js[switch][category] -> list of JS divergences. One panel per seed relation."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    panels = {False: "Same data order", True: "Different data order"}
    for ax, (seed_differs, title) in zip(axes, panels.items()):
        for (start_differs, finish_differs), (label, color) in SERIES.items():
            cat = (start_differs, finish_differs, seed_differs)
            x = [s for s in switches if cat in js[s]]
            if not x:  # two runs that differ in nothing are the same run
                continue
            mean = np.array([np.mean(js[s][cat]) for s in x])
            sd = np.array([np.std(js[s][cat]) for s in x])
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            ax.plot(x, mean, color=color, lw=2, marker="o", ms=5, label=label,
                    ls="--" if not (start_differs or finish_differs) else "-")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("switch step")
        ax.set_xticks(switches)
        ax.set_ylim(bottom=0)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("JS divergence of final models (nats)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("F4c. CNN switching: what moves the destination?", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/cnn_switch")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    with open(os.path.join(a.runs, "runs.json")) as f:
        runs = json.load(f)
    logp = np.load(os.path.join(a.runs, "final_logp.npy"), mmap_mode="r")
    steps = max(r["switch"] for r in runs)  # the unswitched runs
    switches = sorted({0} | {r["switch"] for r in runs})
    js = {s: js_by_category(conditions(runs, s, steps), logp) for s in switches}
    figure(js, switches, os.path.join(a.out, "F4c_cnn_switch.png"))

    final = defaultdict(list)  # final metrics of each (start, finish, switch), over seeds
    for r in runs:
        final[f"{r['start']}->{r['finish']}@{r['switch']}"].append([r["train_loss"], r["test_loss"], r["test_acc"]])
    summary = {
        "js": {str(s): {f"{SERIES[cat[:2]][0]}, {'different' if cat[2] else 'same'} seed":
                        {"mean": np.mean(v), "sd": np.std(v), "n_pairs": len(v)}
                        for cat, v in js[s].items()} for s in switches},
        "final": {k: dict(zip(("train_loss", "test_loss", "test_acc"), np.mean(v, axis=0))) for k, v in final.items()},
    }
    with open(os.path.join(a.out, "cnn_switch_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["js"], indent=1))


if __name__ == "__main__":
    main()
