"""Pick the best learning rate per optimizer from an LR sweep folder (<opt>_<lr>/log.json):
lowest final held-out loss among runs that did not diverge. Prints one "opt lr" line each.
Run: python3 -m p46.pick_lr runs_full/sweep"""
import glob
import json
import math
import os
import sys


def pick(root):
    best = {}
    for d in sorted(glob.glob(os.path.join(root, "*_*"))):
        opt, lr = os.path.basename(d).split("_", 1)
        try:
            with open(os.path.join(d, "log.json")) as f:
                log = json.load(f)
        except FileNotFoundError:
            continue
        if any(e.get("diverged") for e in log):
            continue
        vl = [e["val_loss"] for e in log if "val_loss" in e]
        if not vl or not math.isfinite(vl[-1]):
            continue
        if opt not in best or vl[-1] < best[opt][1]:
            best[opt] = (lr, vl[-1])
    return best


def grid_edge(root, opt, lr):
    lrs = sorted(float(os.path.basename(d).split("_", 1)[1]) for d in glob.glob(os.path.join(root, opt + "_*")))
    return lrs and float(lr) in (lrs[0], lrs[-1])


if __name__ == "__main__":
    for opt in ("sgd", "adamw", "lion"):
        b = pick(sys.argv[1]).get(opt)
        if b:
            print(opt, b[0])
            edge = " WARNING: best LR is at the edge of the grid; extend the sweep" if grid_edge(sys.argv[1], opt, b[0]) else ""
            print(f"{opt}: lr {b[0]} (final val {b[1]:.4f}){edge}", file=sys.stderr)
