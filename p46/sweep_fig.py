"""Week-1 LR sweep figure: final held-out loss vs learning rate per optimizer."""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figures import COL, NAME

sweep, out = sys.argv[1], sys.argv[2]
res = {}
for d in glob.glob(os.path.join(sweep, "*_*/")):
    opt, lr = os.path.basename(d.rstrip("/")).split("_")
    log = json.load(open(os.path.join(d, "log.json")))
    v = [x["val_loss"] for x in log if "val_loss" in x]
    res.setdefault(opt, []).append((float(lr), v[-1]))
fig, ax = plt.subplots(figsize=(5, 3.6))
for o, pts in res.items():
    pts.sort()
    ax.plot(*zip(*pts), marker="o", color=COL[o], label=NAME[o])
ax.set_xscale("log")
ax.set_xlabel("peak learning rate")
ax.set_ylabel("held-out loss after 600 steps")
ax.set_title("LR sweep (cosine, 30 warmup steps)")
ax.legend()
fig.tight_layout()
fig.savefig(out, dpi=150)
print(json.dumps({o: sorted(p) for o, p in res.items()}, indent=1))
