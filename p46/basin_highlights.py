"""Five summary figures (H1 to H5) of the basin.py results: one finding per figure, with the
optimizers or pulse lengths pooled wherever the detailed figures of basin_fig.py split them.
Each is also saved without its title and subtitle, as *_cropped.png."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from .basin_fig import ARCH_NAME, LENGTH_COLOR, OPT, load, lr_table, style

GRAY = "#898781"
INK = "#1f1e1d"


def panels(n_rows, archs, height=3.0):
    """A grid of axes with one column per architecture, named on top."""
    fig, axes = plt.subplots(n_rows, len(archs), figsize=(3.6 * len(archs), height * n_rows + 0.9), squeeze=False)
    for ax, arch in zip(axes[0], archs):
        ax.set_title(ARCH_NAME[arch], loc="left", fontsize=10, fontweight="bold")
    for ax in axes.flat:
        style(ax)
    return fig, axes


def finish(fig, title, subtitle, out):
    """Save the figure under a title and subtitle, and again as *_cropped.png without them."""
    height = fig.get_figheight()
    lines = subtitle.count("\n") + 1
    header = [fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK),
              fig.text(0.01, 0.985 - 0.42 / height, subtitle, ha="left", va="top", fontsize=9.5, color="#55534e")]
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.44 + 0.18 * lines) / height))
    fig.savefig(out, dpi=160)
    for text in header:
        text.set_visible(False)
    fig.savefig(out.replace(".png", "_cropped.png"), dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def steps_axis(ax, starts, label):
    """Start steps are spaced evenly: they are roughly doubling, and include 0."""
    ax.set_xticks(range(len(starts)), starts)
    ax.set_xlabel(label)


def fig_lottery(lr, warmup, out):
    """Top: barrier between data orders against the LR. Bottom: against the warmup length,
    at each optimizer's fastest LR."""
    fig, axes = panels(2, list(lr))
    for (top, bottom), arch in zip(axes.T, lr):
        for opt, (name, color, marker) in OPT.items():
            rows = lr_table(lr[arch])[opt]
            fastest = min(rows, key=lambda r: r["steps"])["lr"]
            top.plot([r["lr"] / fastest for r in rows], [r["barrier"] for r in rows], color=color, marker=marker,
                     ms=4.5, lw=1.8, label=name)
            rows = sorted((r for r in warmup[arch] if r["opt"] == opt), key=lambda r: r["warmup"])
            bottom.plot(range(len(rows)), [np.mean(r["barrier"]) for r in rows], color=color, marker=marker, ms=4.5,
                        lw=1.8)
        top.axvline(1, color=GRAY, lw=0.8, ls=":")
        top.set_xscale("log")
        top.set_xlabel("LR / the optimizer's fastest LR")
        steps_axis(bottom, sorted({r["warmup"] for r in warmup[arch]}), "warmup steps, at the fastest LR")
        for ax in (top, bottom):
            ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("barrier between data orders (nats)")
    axes[1, 0].set_ylabel("barrier between data orders (nats)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, "H1. A large learning rate lets the data order pick the basin; a long warmup takes it back",
           "Same init and optimizer, three data orders, all stopped at the same train loss. "
           "Barrier 0 means the runs end in one basin.", out)


def fig_window(pulse, out):
    """Barrier between a pulsed and the unpulsed SGD run against the start of a 100-step
    pulse, one line per pulse optimizer."""
    fig, axes = panels(1, list(pulse), height=3.3)
    for ax, (arch, rows) in zip(axes[0], pulse.items()):
        starts = sorted({r["start"] for r in rows})

        def line(pulse_opt, length, **kw):
            sel = sorted((r for r in rows if r["pulse"] == pulse_opt and r["length"] == length),
                         key=lambda r: r["start"])
            ax.plot(range(len(starts)), [np.mean(r["vs_unpulsed"]) for r in sel], **kw)

        for opt, (name, color, marker) in OPT.items():
            line(opt, 100, color=color, marker=marker, ms=4.5, lw=1.8, label=f"pulse of {name}")
        line(None, 0, color=GRAY, lw=1.2, ls="--", label="no pulse")
        steps_axis(ax, starts, "step at which the pulse starts")
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("barrier to unpulsed SGD (nats)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, "H2. A 100-step switch of optimizer changes the basin only if it comes early",
           "SGD runs with one pulse of another optimizer (or of SGD at a larger LR), against the same run without it. "
           "A pulse ramps its LR over 20 steps.", out)


def fig_dose(pulse, out):
    """Top: barrier to the unpulsed run. Bottom: JS divergence to it, above the no-pulse
    control. Both against the pulse start, one line per pulse length, median over optimizers."""
    fig, axes = panels(2, list(pulse))
    for (top, bottom), (arch, rows) in zip(axes.T, pulse.items()):
        starts = sorted({r["start"] for r in rows})
        control = {r["start"]: np.mean(r["js_vs_unpulsed"]) for r in rows if r["pulse"] is None}
        for length, color in LENGTH_COLOR.items():
            at = [[r for r in rows if r["length"] == length and r["start"] == t] for t in starts]
            top.plot(range(len(starts)), [np.median([np.mean(r["vs_unpulsed"]) for r in sel]) for sel in at],
                     color=color, marker="o", ms=4.5, lw=1.8, label=f"{length}-step pulse")
            bottom.plot(range(len(starts)),
                        [np.median([np.mean(r["js_vs_unpulsed"]) - control[t] for r in sel]) for t, sel in zip(starts, at)],
                        color=color, marker="o", ms=4.5, lw=1.8)
        bottom.axhline(0, color=GRAY, lw=0.8)
        steps_axis(top, starts, "step at which the pulse starts")
        steps_axis(bottom, starts, "step at which the pulse starts")
        top.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("barrier to unpulsed SGD (nats)")
    axes[1, 0].set_ylabel("JS to unpulsed SGD,\nabove the no-pulse control (nats)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, "H3. Timing decides the basin, dose shifts the function",
           "Top: the barrier falls to zero with the pulse's start. Bottom: the shift in test predictions is ordered by "
           "the pulse's length at every start,\nand a 400-step pulse shifts them whenever it comes; the shift of a "
           "shorter pulse fades for late starts. Median over the four pulse optimizers.", out)


def fig_widening(kick, radius, out):
    """Top: barrier after a pulse, after the first pulse's weight change applied later, and
    after noise of that size. Bottom: the largest tolerated kick against the distance from the init."""
    kinds = {"native": ("a pulse at this step", "#2a78d6", "-"),
             "transplant": ("the step-0 pulse's weight change, here", "#eb6834", "-"),
             "random": ("random noise of that size", GRAY, "--")}
    directions = {"pulse": ("towards an early pulse's effect", "#2a78d6", "o"),
                  "random": ("in a random direction", GRAY, "s")}
    fig, axes = panels(2, list(radius))
    for (top, bottom), arch in zip(axes.T, radius):
        starts = sorted({r["start"] for r in kick[arch]})
        for kind, (label, color, ls) in kinds.items():
            top.plot(range(len(starts)), [np.mean([r[kind] for r in kick[arch] if r["start"] == t]) for t in starts],
                     color=color, ls=ls, lw=1.8, marker="o", ms=4.5, label=label)
        steps_axis(top, starts, "step at which the kick is applied")
        top.set_ylim(0, 1.4 * top.get_ylim()[1])  # room for the legend

        rows = radius[arch]
        for direction, (label, color, marker) in directions.items():
            at = [[r for r in rows if r["direction"] == direction and r["start"] == t]
                  for t in sorted({r["start"] for r in rows})]
            moved, tolerated = (np.array([np.mean([r[key] for r in sel]) for sel in at]) for key in ("moved", "radius"))
            slope, intercept = np.polyfit(moved, tolerated, 1)
            bottom.plot(moved, intercept + slope * moved, color=color, lw=1.2)
            bottom.plot(moved, tolerated, color=color, marker=marker, ms=5.5, lw=0, mec="white", mew=0.8,
                        label=f"{label}: slope {slope:.2f}")
        bottom.set_xlabel("distance moved from the init when kicked")
        bottom.set_ylim(0, 1.3 * bottom.get_ylim()[1])  # room for the legend
        bottom.legend(fontsize=7.5, frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("barrier to unpulsed SGD (nats)")
    axes[1, 0].set_ylabel("largest tolerated kick (weight norm)")
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    finish(fig, "H4. The window closes because the basin widens, linearly with the distance from the init",
           "Top: the weight change that changes the basin at step 0 matters less the later it is applied (mean over "
           "pulse optimizers).\n"
           "Bottom: the kick the run tolerates (barrier under 0.05) grows linearly.", out)


def fig_angle(pulse, out):
    """Barrier between each pulsed run and the unpulsed run against the angle between their
    displacements from the shared init, with the median barrier in 5-degree bins."""
    fig, axes = panels(1, list(pulse), height=3.5)
    for ax, (arch, rows) in zip(axes[0], pulse.items()):
        rows = [r for r in rows if r["pulse"]]
        angle = np.degrees(np.arccos([c for r in rows for c in r["cos_vs_unpulsed"]]))
        barrier = np.array([b for r in rows for b in r["vs_unpulsed"]])
        opt = np.array([r["pulse"] for r in rows for _ in r["vs_unpulsed"]])
        for name, (label, color, marker) in OPT.items():
            ax.scatter(angle[opt == name], barrier[opt == name], s=13, alpha=0.6, color=color, marker=marker, lw=0,
                       label=f"pulse of {label}")
        edges = np.arange(5 * np.floor(angle.min() / 5), angle.max() + 5, 5)
        bins = [(angle >= lo) & (angle < lo + 5) for lo in edges]
        ax.plot([lo + 2.5 for lo, b in zip(edges, bins) if b.sum() >= 3],
                [np.median(barrier[b]) for b in bins if b.sum() >= 3], color=INK, lw=1.6, label="median")
        ax.text(0.04, 0.95, f"rank correlation {spearmanr(angle, barrier)[0]:.2f}", transform=ax.transAxes,
                va="top", fontsize=8.5, color=INK)
        ax.set_xlabel("angle at the init (degrees)")
        ax.set_ylim(bottom=-0.02 * barrier.max())
    axes[0, 0].set_ylabel("barrier to unpulsed SGD (nats)")
    for handle in axes[0, -1].legend(fontsize=8, frameon=False, loc="center left").legend_handles:
        handle.set_alpha(1)
    finish(fig, "H5. One angle predicts whether a pulsed run stays in the basin",
           "Each point is a pulsed run (any pulse optimizer, length and start). x: angle between its displacement "
           "from the init and the unpulsed run's.", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/basin")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    lr, pulse, kick, warmup, radius = (load(a.results, experiment)
                                       for experiment in ("lr", "pulse", "kick", "warmup", "radius"))
    fig_lottery(lr, warmup, os.path.join(a.out, "H1_lottery.png"))
    fig_window(pulse, os.path.join(a.out, "H2_window.png"))
    fig_dose(pulse, os.path.join(a.out, "H3_timing_vs_dose.png"))
    fig_widening(kick, radius, os.path.join(a.out, "H4_widening_basin.png"))
    fig_angle(pulse, os.path.join(a.out, "H5_angle.png"))


if __name__ == "__main__":
    main()
