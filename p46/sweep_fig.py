"""Week-1 LR sweep figure: final held-out loss vs learning rate per optimizer.

Usage: python3 -m p46.sweep_fig <sweep_dir> <out.png>
Runs that diverged (no finite final loss) are reported but left off the plot.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figures import COL, NAME


def main(sweep, out):
    res, diverged, steps, warmup = {}, [], set(), set()
    for d in sorted(glob.glob(os.path.join(sweep, "*_*/"))):
        name = os.path.basename(d.rstrip("/"))
        opt, lr = name.split("_")
        with open(os.path.join(d, "args.json")) as f:
            args = json.load(f)
        with open(os.path.join(d, "log.json")) as f:
            log = json.load(f)
        steps.add(args["steps"])
        warmup.add(args["warmup"])
        final = [x["val_loss"] for x in log if x.get("step") == args["steps"] and "val_loss" in x]
        if not final or any(x.get("diverged") for x in log):
            diverged.append(name)
            continue
        res.setdefault(opt, []).append((float(lr), final[0]))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for o, pts in res.items():
        pts.sort()
        ax.plot(*zip(*pts), marker="o", color=COL[o], label=NAME[o])
    ax.set_xscale("log")
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel(f"held-out loss after {'/'.join(map(str, sorted(steps)))} steps")
    ax.set_title(f"LR sweep (cosine, {'/'.join(map(str, sorted(warmup)))} warmup steps)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(json.dumps({"final_loss": {o: sorted(p) for o, p in res.items()}, "diverged": diverged}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
