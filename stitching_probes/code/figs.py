import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1]; OUTD = sys.argv[2]
COL = {"sgd": "#1f77b4", "adamw": "#d62728", "lion": "#2ca02c"}
PAIR_COL = {"sgd-adamw": "#9467bd", "sgd-lion": "#17becf", "adamw-lion": "#ff7f0e"}
NAME = {"sgd": "SGD", "adamw": "AdamW", "lion": "Lion"}
LAY = ["emb", "block 1", "block 2", "block 3", "block 4"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.8})
OPTS = ["sgd", "adamw", "lion"]

# ---------- probes ----------
p = json.load(open(f"{D}/probes.json"))
tasks = ["previous char", "char 3 back", "position in word", "position in context", "position in line", "next-char class"]
fig, ax = plt.subplots(1, 6, figsize=(13, 2.6), sharex=True)
for j, t in enumerate(tasks):
    for o in OPTS:
        a = np.array([[q["acc"][f"{t}|{k}"] for k in range(5)] for q in p if q["o"] == o])
        m, s = a.mean(0), a.std(0)
        ax[j].plot(range(5), m, "-o", ms=3.5, color=COL[o], label=NAME[o]); ax[j].fill_between(range(5), m - s, m + s, color=COL[o], alpha=0.2, lw=0)
    ax[j].set_title(t); ax[j].set_xticks(range(5)); ax[j].set_xticklabels(["emb", "1", "2", "3", "4"])
    ax[j].set_xlabel("block")
ax[0].set_ylabel("held-out probe accuracy"); ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("Linear probes on each optimizer's residual stream at matched loss (mean ± sd over 3 data orders)", y=1.02, fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUTD}/P1_probes.png", dpi=200, bbox_inches="tight"); plt.close()

# ---------- stitching ----------
try: st = json.load(open(f"{D}/stitch.json"))
except FileNotFoundError: sys.exit(0)
selfL = {(tuple(r["B"]), r["k"]): r for r in st if r["A"] == r["B"]}
def penalty(r, key): return r[key] - selfL[(tuple(r["B"]), r["k"])][key]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
summary = {}
for j, (key, title) in enumerate([("L_ls", "least-squares affine map"), ("L_task", "affine map trained on LM loss"), ("r2", None)]):
    groups = {}
    for r in st:
        if r["A"] == r["B"]: continue
        oa, ob = r["A"][0], r["B"][0]
        if j >= 2: pass
        g = f"floor {oa}" if oa == ob else "-".join(sorted([oa, ob], key=OPTS.index))
        v = r[key] if key == "r2" else penalty(r, key)
        groups.setdefault(g, {}).setdefault(r["k"], []).append(v)
    for g, d in groups.items():
        m = np.array([np.mean(d[k]) for k in range(5)]); s = np.array([np.std(d[k]) for k in range(5)])
        summary[f"{key}|{g}"] = [m.tolist(), s.tolist()]
        if j >= 2: continue
        m, s = m[1:], s[1:]
        if g.startswith("floor"):
            o = g.split()[1]; ax[j].plot(range(4), m, "--", lw=1.2, color=COL[o], label=f"{NAME[o]} vs {NAME[o]} (other seed)")
        else:
            a, b = g.split("-"); ax[j].plot(range(4), m, "-o", ms=3.5, color=PAIR_COL[g], label=f"{NAME[a]} ↔ {NAME[b]}")
            ax[j].fill_between(range(4), m - s, m + s, color=PAIR_COL[g], alpha=0.15, lw=0)
    if j >= 2: continue
    ax[j].set_xticks(range(4)); ax[j].set_xticklabels(LAY[1:]); ax[j].set_title(title); ax[j].set_xlabel("stitch after (A below, B above)")
ax[0].set_ylabel("stitching penalty (nats)\nover B stitched to itself")
h, l = ax[1].get_legend_handles_labels(); o = sorted(range(len(l)), key=lambda i: ("↔" in l[i], l[i])); ax[1].legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(f"{OUTD}/P2_stitching.png", dpi=200, bbox_inches="tight"); plt.close()
json.dump(summary, open(f"{D}/stitch_summary.json", "w"), indent=1)
for k, v in summary.items(): print(f"{k:28s}", " ".join(f"{x:+.3f}±{s:.3f}" for x, s in zip(*v)))
