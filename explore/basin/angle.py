"""Is the barrier between two destinations a function of the angle between their displacements
from the shared init? Random pairs from the 5-seed switching grid (same switch level)."""
import random

import numpy as np
import torch

from .lib import DEV, load, loss_at, model_and_data

runs, W, logp, trunks, Wt, init = load()
W, init = W.to(DEV), init.to(DEV)
model, data, mon, test = model_and_data()
random.seed(0)
by_level = {}
for i, r in enumerate(runs):
    by_level.setdefault(r["switch"], []).append(i)
pairs = [tuple(random.sample(by_level[random.choice(list(by_level))], 2)) for _ in range(6000)]
e = {}
rows = []
for i, j in pairs:
    for k in (i, j):
        if k not in e:
            e[k] = loss_at(model, W[k], *mon)
    b = max(0.0, *[loss_at(model, torch.lerp(W[i], W[j], a), *mon) - ((1 - a) * e[i] + a * e[j]) for a in (0.25, 0.5, 0.75)])
    di, dj = W[i] - init, W[j] - init
    a, c = runs[i], runs[j]
    rows.append((b, torch.dot(di, dj).item() / (di.norm() * dj.norm()).item(), (W[i] - W[j]).norm().item(), di.norm().item(), dj.norm().item(),
                 a["switch"], a["start"] == c["start"], a["finish"] == c["finish"], a["seed"] == c["seed"],
                 ["sgd", "adam", "lion", "muon"].index(a["finish"]), ["sgd", "adam", "lion", "muon"].index(c["finish"])))
R = np.array(rows, dtype=float)
np.save("explore/out/angle.npy", R)
from scipy.stats import spearmanr
b, cos, dist = R[:, 0], R[:, 1], R[:, 2]
rel = dist / np.sqrt(R[:, 3] * R[:, 4])
print("spearman barrier~cos %.3f  barrier~dist %.3f  barrier~dist/geomean-norm %.3f" % (spearmanr(b, cos)[0], spearmanr(b, dist)[0], spearmanr(b, rel)[0]))
print("pearson  barrier~cos %.3f  barrier~dist %.3f" % (np.corrcoef(b, cos)[0, 1], np.corrcoef(b, dist)[0, 1]))
edges = np.quantile(cos, np.linspace(0, 1, 13))
print("cos bin: mean barrier, sd, 10th-90th pct, n")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (cos >= lo) & (cos <= hi)
    print(f"  cos {lo:.2f}-{hi:.2f}: {b[m].mean():.3f} sd {b[m].std():.3f}  [{np.quantile(b[m], .1):.3f}, {np.quantile(b[m], .9):.3f}]  n={m.sum()}")
print("within finisher-pair classes: spearman barrier~cos")
names = ["sgd", "adam", "lion", "muon"]
for x in range(4):
    for y in range(x, 4):
        m = ((R[:, 9] == x) & (R[:, 10] == y)) | ((R[:, 9] == y) & (R[:, 10] == x))
        if m.sum() > 30:
            print(f"  {names[x]}-{names[y]}: rho {spearmanr(b[m], cos[m])[0]:.3f}  mean cos {cos[m].mean():.2f} mean barrier {b[m].mean():.3f} n={m.sum()}")
