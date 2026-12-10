"""Figures F7 (learning-rate regimes), F8 (pulse window), F9 (kicks), F10 (angle at the
init), F11 (warmup) and F12 (tolerated kick) and a summary for basin.py."""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ARCH_NAME = {"cnn": "CNN", "mlp": "MLP", "vit": "Tiny ViT", "resnet": "ResNet"}
OPT = {"sgd": ("SGD+mom", "#2a78d6", "o"), "adam": ("Adam", "#eb6834", "s"),
       "lion": ("Lion", "#1baf7a", "^"), "muon": ("Muon", "#eda100", "D")}  # name, color, marker
LENGTH_COLOR = {25: "#9cc3f0", 100: "#2a78d6", 400: "#0f3d78"}  # pulse length: light to dark
GRID = "#e1e0d9"


def load(results, experiment):
    """{arch: result} for the architectures that have run this experiment."""
    out = {}
    for arch in ARCH_NAME:
        path = os.path.join(results, f"{arch}_{experiment}.json")
        if os.path.exists(path):
            with open(path) as f:
                out[arch] = json.load(f)
    return out


def lr_table(result):
    """{optimizer: rows sorted by LR}; a row has the mean steps and test loss over data orders,
    the mean barrier and JS between data orders, and by how much the soup of the data orders
    (one model with their average weights) lowers the test loss, all at one LR."""
    stats = defaultdict(lambda: defaultdict(list))
    for r in result["runs"]:
        stats[r["opt"], r["lr"]]["steps"].append(r["steps"])
        stats[r["opt"], r["lr"]]["test_loss"].append(r["test_loss"])
    for p in result["pairs"]:
        if p["a"] == p["b"]:
            stats[tuple(p["a"])]["barrier"].append(p["barrier"])
            stats[tuple(p["a"])]["js"].append(p["js"])
    soup = {(r["opt"], r["lr"]): r["test_loss"] for r in result["soups"]}
    table = defaultdict(list)
    for (opt, lr), s in sorted(stats.items()):
        row = {"lr": lr} | {k: float(np.mean(v)) for k, v in s.items()}
        table[opt].append(row | {"soup_gain": row["test_loss"] - soup[opt, lr]})
    return table


def between(result, a, b):
    """Mean barrier and JS between the runs of two (optimizer, LR) conditions."""
    pairs = [p for p in result["pairs"] if sorted([tuple(p["a"]), tuple(p["b"])]) == sorted([a, b])]
    return {"barrier": float(np.mean([p["barrier"] for p in pairs])), "js": float(np.mean([p["js"] for p in pairs]))}


def early_vs_late(rows):
    """{pulse length: mean barrier and mean JS above the no-pulse control, for pulses at the
    two earliest and at the two latest starts}, over all pulse optimizers."""
    starts = sorted({r["start"] for r in rows})
    control = {r["start"]: np.mean(r["js_vs_unpulsed"]) for r in rows if r["pulse"] is None}
    out = {}
    for length in sorted({r["length"] for r in rows if r["pulse"]}):
        for when, chosen in (("early", starts[:2]), ("late", starts[-2:])):
            sel = [r for r in rows if r["length"] == length and r["start"] in chosen]
            out.setdefault(length, {})[when] = {
                "barrier": float(np.mean([r["vs_unpulsed"] for r in sel])),
                "js_above_control": float(np.mean([np.mean(r["js_vs_unpulsed"]) - control[r["start"]] for r in sel]))}
    return out


def kick_sizes(rows):
    """{pulse optimizer: {start: mean size of the weight change that a pulse there causes}}."""
    return {opt: {t: float(np.mean([r["size"] for r in rows if r["pulse"] == opt and r["start"] == t]))
                  for t in sorted({r["start"] for r in rows})} for opt in OPT}


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def fig_lr(tables, out):
    """Rows: architectures. Columns: barrier between data orders, steps, test loss and the
    gain from averaging weights, against the LR relative to each optimizer's fastest LR."""
    columns = {"barrier": "barrier between data orders (nats)", "steps": "steps to the end loss",
               "test_loss": "test loss at the end loss", "soup_gain": "test loss: runs minus their soup"}
    fig, axes = plt.subplots(len(tables), 4, figsize=(14.5, 3.1 * len(tables)), squeeze=False)
    for row, (arch, table) in zip(axes, tables.items()):
        for ax, (key, ylabel) in zip(row, columns.items()):
            for opt, (name, color, marker) in OPT.items():
                rows = table[opt]
                fastest = min(rows, key=lambda r: r["steps"])["lr"]
                ax.plot([r["lr"] / fastest for r in rows], [r[key] for r in rows], color=color, marker=marker,
                        ms=4.5, lw=1.8, label=name)
            ax.axvline(1, color="#898781", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xlabel("LR / fastest LR of the optimizer")
            ax.set_ylabel(ylabel)
            if key == "steps":
                ax.set_yscale("log")
            if key == "test_loss":  # at least 0.3 nats tall, so that a flat curve is not blown up to its noise
                low, high = ax.get_ylim()
                ax.set_ylim(low, max(high, low + 0.3))
            if key == "soup_gain":
                ax.axhline(0, color="#898781", lw=0.8)
            style(ax)
        row[0].set_title(ARCH_NAME[arch], loc="left", fontsize=10, fontweight="bold")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("F7. At a large enough LR the data order picks the basin; x = 1 is each optimizer's fastest LR",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_pulse(results, key, ylabel, title, out):
    """Rows: architectures. Columns: pulse optimizers. Distance `key` between pulsed and
    unpulsed destinations against the step at which the pulse starts, one line per pulse length."""
    opts = list(OPT)
    fig, axes = plt.subplots(len(results), len(opts), figsize=(12, 2.9 * len(results)), squeeze=False, sharey="row")
    for row, (arch, rows) in zip(axes, results.items()):
        starts = sorted({r["start"] for r in rows})
        x = range(len(starts))

        def line(ax, pulse, length, **kw):
            sel = sorted((r for r in rows if r["pulse"] == pulse and r["length"] == length), key=lambda r: r["start"])
            ax.plot(x, [np.mean(r[key]) for r in sel], marker="o", ms=4, **kw)

        for ax, opt in zip(row, opts):
            line(ax, None, 0, color="#898781", lw=1.2, ls="--", label="no pulse")
            for length, color in LENGTH_COLOR.items():
                line(ax, opt, length, color=color, lw=1.8, label=f"{length} steps")
            ax.set_xticks(x, starts)
            ax.set_xlabel("step at which the pulse starts")
            ax.set_title(f"{ARCH_NAME[arch]}: pulse of {OPT[opt][0]}", fontsize=9.5)
            style(ax)
        row[0].set_ylabel(ylabel)
        row[0].set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8, frameon=False, title="pulse length", title_fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_kick(results, out):
    """Rows: architectures. Columns: pulse optimizers. Barrier to the unpulsed destination
    after three kinds of kick, against the step at which the kick is applied."""
    kinds = {"native": ("a pulse at this step", "#2a78d6", "-"),
             "transplant": ("the first pulse's effect, applied here", "#eb6834", "-"),
             "random": ("random noise of that size", "#898781", "--")}
    fig, axes = plt.subplots(len(results), len(OPT), figsize=(12, 2.9 * len(results)), squeeze=False, sharey="row")
    for row, (arch, rows) in zip(axes, results.items()):
        starts = sorted({r["start"] for r in rows})
        for ax, opt in zip(row, OPT):
            for kind, (label, color, ls) in kinds.items():
                mean = [np.mean([r[kind] for r in rows if r["pulse"] == opt and r["start"] == t]) for t in starts]
                ax.plot(range(len(starts)), mean, color=color, ls=ls, lw=1.8, marker="o", ms=4, label=label)
            ax.set_xticks(range(len(starts)), starts)
            ax.set_xlabel("step at which the kick is applied")
            ax.set_title(f"{ARCH_NAME[arch]}: effect of a pulse of {OPT[opt][0]}", fontsize=9.5)
            style(ax)
        row[0].set_ylabel("barrier to unpulsed SGD (nats)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("F9. The same weight change matters less the later it is applied", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_warmup(results, out):
    """One panel per architecture: barrier between data orders at each optimizer's fastest
    LR, against the length of the LR warmup."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.4), squeeze=False)
    for ax, (arch, rows) in zip(axes[0], results.items()):
        warmups = sorted({r["warmup"] for r in rows})
        for opt, (name, color, marker) in OPT.items():
            sel = sorted((r for r in rows if r["opt"] == opt), key=lambda r: r["warmup"])
            ax.plot(range(len(warmups)), [np.mean(r["barrier"]) for r in sel], color=color, marker=marker, ms=4.5,
                    lw=1.8, label=name)
        ax.set_xticks(range(len(warmups)), warmups)
        ax.set_xlabel("warmup steps")
        ax.set_ylabel("barrier between data orders (nats)")
        ax.set_ylim(bottom=0)
        ax.set_title(ARCH_NAME[arch], loc="left", fontsize=10, fontweight="bold")
        style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("F11. A longer warmup takes the choice of basin away from the data order", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_radius(results, out):
    """One panel per architecture: the size of kick the basin tolerates against how far the
    SGD run has moved from the init when the kick is applied."""
    kinds = {"pulse": ("in the direction of an early pulse's effect", "#2a78d6", "o"),
             "random": ("in a random direction", "#898781", "s")}
    fig, axes = plt.subplots(1, len(results), figsize=(3.9 * len(results), 3.6), squeeze=False)
    for ax, (arch, rows) in zip(axes[0], results.items()):
        starts = sorted({r["start"] for r in rows})
        for direction, (label, color, marker) in kinds.items():
            sel = [[r for r in rows if r["direction"] == direction and r["start"] == t] for t in starts]
            moved, radius = (np.array([np.mean([r[key] for r in at_start]) for at_start in sel])
                             for key in ("moved", "radius"))
            slope, intercept = np.polyfit(moved, radius, 1)
            ax.plot(moved, radius, color=color, marker=marker, ms=4.5, lw=0, label=f"{label} (slope {slope:.2f})")
            ax.plot(moved, intercept + slope * moved, color=color, lw=1.2)
        ax.set_xlabel("distance moved from the init when kicked")
        ax.set_ylabel("largest tolerated kick (weight norm)")
        ax.set_ylim(0, 1.25 * ax.get_ylim()[1])  # room for the legend
        ax.set_title(ARCH_NAME[arch], loc="left", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        style(ax)
    fig.suptitle("F12. The kick the basin tolerates grows linearly with the distance moved from the init", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_angle(lr, pulse, out):
    """Barrier between two destinations against the cosine of the angle between them as seen
    from the shared init. Top: all pairs of the `lr` experiment (without the 2% with the
    largest barriers). Bottom: every pulsed run of the `pulse` experiment against the unpulsed run."""
    archs = [arch for arch in lr if arch in pulse]
    fig, axes = plt.subplots(2, len(archs), figsize=(4.2 * len(archs), 6.6), squeeze=False)
    for (top, bottom), arch in zip(axes.T, archs):
        pairs = lr[arch]["pairs"]
        same = np.array([p["a"][0] == p["b"][0] for p in pairs])
        for mask, label, color in ((~same, "different optimizers", "#2a78d6"), (same, "same optimizer", "#eb6834")):
            top.scatter(np.array([p["cos"] for p in pairs])[mask], np.array([p["barrier"] for p in pairs])[mask],
                        s=5, alpha=0.35, color=color, lw=0, label=label)
        cut = np.quantile([p["barrier"] for p in pairs], 0.98)  # the largest 2% are cut off
        top.set_ylim(-0.03 * cut, cut)
        top.set_title(f"{ARCH_NAME[arch]}: pairs of runs from the LR grid", loc="left", fontsize=9.5)
        for opt, (name, color, marker) in OPT.items():
            rows = [r for r in pulse[arch] if r["pulse"] == opt]
            bottom.scatter([c for r in rows for c in r["cos_vs_unpulsed"]], [b for r in rows for b in r["vs_unpulsed"]],
                           s=9, alpha=0.6, color=color, marker=marker, lw=0, label=f"pulse of {name}")
        bottom.set_title(f"{ARCH_NAME[arch]}: pulsed runs against unpulsed SGD", loc="left", fontsize=9.5)
        for ax in (top, bottom):
            ax.set_xlabel("cosine of the angle at the init")
            ax.set_ylabel("barrier (nats)")
            style(ax)
    for ax in axes[:, 0]:
        for handle in ax.legend(fontsize=8, frameon=False, markerscale=2.5).legend_handles:
            handle.set_alpha(1)
    fig.suptitle("F10. Barrier between two destinations against their angle at the init", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/basin")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    lr, pulse, kick, warmup, radius = (load(a.results, experiment)
                                       for experiment in ("lr", "pulse", "kick", "warmup", "radius"))
    tables = {arch: lr_table(result) for arch, result in lr.items()}
    figures = [  # (function, its arguments, file name); a figure is left out until its experiments have run
        (fig_lr, [tables], "F7_basin_lr.png"),
        (fig_pulse, [pulse, "vs_unpulsed", "barrier to unpulsed SGD (nats)",
                     "F8. A brief switch of optimizer changes the basin only early in training"], "F8_basin_pulse.png"),
        (fig_pulse, [pulse, "js_vs_unpulsed", "JS to unpulsed SGD (nats)",
                     "F8b. The same pulses in function space: JS divergence of test predictions"],
         "F8b_basin_pulse_js.png"),
        (fig_kick, [kick], "F9_basin_kick.png"),
        (fig_angle, [lr, pulse], "F10_basin_angle.png"),
        (fig_warmup, [warmup], "F11_basin_warmup.png"),
        (fig_radius, [radius], "F12_basin_radius.png"),
    ]
    for fig, args, name in figures:
        if all(args[:2] if fig is fig_angle else args[:1]):
            fig(*args, os.path.join(a.out, name))

    summary = {}
    for arch, table in tables.items():
        # each optimizer at the LR where the data order matters least, and at its largest LR
        low = {opt: (opt, min(rows, key=lambda r: r["barrier"])["lr"]) for opt, rows in table.items()}
        high = {opt: (opt, rows[-1]["lr"]) for opt, rows in table.items()}
        summary[arch] = {
            "per_lr": table,
            "low_lr": {opt: lr_ for opt, (_, lr_) in low.items()},
            "low_vs_low": {f"{a_}-{b_}": between(lr[arch], low[a_], low[b_]) for a_ in low for b_ in low if a_ <= b_},
            "low_vs_high": {opt: between(lr[arch], low[opt], high[opt]) for opt in low},
            "barrier_vs_cos_spearman": float(spearmanr([p["barrier"] for p in lr[arch]["pairs"]],
                                                       [p["cos"] for p in lr[arch]["pairs"]])[0]),
            "pulse_early_vs_late": early_vs_late(pulse[arch]) if arch in pulse else {},
            "barrier_vs_cos_spearman_pulse": float(spearmanr(
                [b for r in pulse[arch] for b in r["vs_unpulsed"]],
                [c for r in pulse[arch] for c in r["cos_vs_unpulsed"]])[0]) if arch in pulse else None,
            # mean size of the weight change a pulse causes, by pulse optimizer and start step
            "kick_size": kick_sizes(kick[arch]) if arch in kick else {},
        }
    with open(os.path.join(a.out, "basin_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for arch, s in summary.items():
        print(arch, "low LRs:", s["low_lr"], "| barrier vs cos, Spearman:", round(s["barrier_vs_cos_spearman"], 3))
        for key in ("low_vs_low", "low_vs_high"):
            print(f"  {key}: " + ", ".join(f"{k} barrier {v['barrier']:.3f} JS {v['js']:.3f}"
                                           for k, v in s[key].items()))


if __name__ == "__main__":
    main()
