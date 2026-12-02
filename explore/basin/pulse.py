"""Sandwich switching: SGD (tuned, subcritical) all the way, except a pulse of K steps of another
optimizer starting at step t. Three children per (pulse, t, K) share the trunk up to t and differ
in data order from t on. Reports the barrier among children (did the pulse let data order pick
the basin?) and between each child and the unpulsed SGD run (did the pulse leave SGD's basin?).
argv: pulse optimizer, pulse lr."""
import itertools
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import p46.cnn_switch as cs
from p46.train import make_optimizer
from .arch import END, TAG
from .lib import loss_at

BASE, BASE_LR = "sgd", float(__import__("os").environ.get("BASE_LR", cs.LRS["sgd"]))
pulse_opt, pulse_lr = sys.argv[1], float(sys.argv[2])
STARTS = tuple(int(t) for t in __import__("os").environ.get("STARTS", "0,50,100,200,400,800,1600").split(","))
LENGTHS = (25, 100, 400)
NCHILD, MAX = 3, 15000
dev = "cuda"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
data = cs.load_cifar("data/cifar10", dev)
torch.manual_seed(0)
model = cs.make_cnn().to(dev)
init = parameters_to_vector(model.parameters()).detach().clone()
mon = tuple(t[:2000] for t in data["monitor"])
x, y = data["train"]


def segment(w, opt_name, lr, seed, start, stop, warmup, snapshot_at=()):
    """Train from weights w over steps [start, stop) (stop=None: until END). Returns (step, weights, snapshots)."""
    vector_to_parameters(w.clone(), model.parameters())
    opt = make_optimizer(opt_name, model.parameters(), lr, wd=0.0)
    snaps = {}
    step = start
    while True:
        if step in snapshot_at:
            snaps[step] = parameters_to_vector(model.parameters()).detach().clone()
        if stop is None and step % 10 == 0 and cs.evaluate(model, *data["monitor"])[1] <= END:
            break
        if step == stop or step - start > MAX:
            break
        for group in opt.param_groups:
            group["lr"] = lr * (min(1.0, (step + 1) / cs.WARMUP) if warmup else 1.0)
        idx = cs.batch_indices(seed, step, len(x)).to(dev)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cs.CLIP)
        opt.step()
        step += 1
    return step, parameters_to_vector(model.parameters()).detach().clone(), snaps


def barrier(a, b):
    ea, eb = loss_at(model, a, *mon), loss_at(model, b, *mon)
    return max(0.0, *[loss_at(model, torch.lerp(a, b, t), *mon) - ((1 - t) * ea + t * eb) for t in (0.25, 0.5, 0.75)])


t0 = time.time()
end_step, base, trunk = segment(init, BASE, BASE_LR, 0, 0, None, True, snapshot_at=STARTS)
print(f"unpulsed {BASE} lr {BASE_LR}: {end_step} steps", flush=True)
out = []
for t in STARTS:
    for K in (0,) + LENGTHS:
        if K == 0 and pulse_opt != "sgd":
            continue  # the no-pulse control is run once, with the sgd pulse job
        ws, ends = [], []
        for child in range(NCHILD):
            seed = 1000 * (child + 1)
            w = trunk[t]
            if K:
                _, w, _ = segment(w, pulse_opt, pulse_lr, seed, t, t + K, False)
            e, w, _ = segment(w, BASE, BASE_LR, seed, t + K, None, True)
            ws.append(w)
            ends.append(e)
        among = np.mean([barrier(ws[i], ws[j]) for i, j in itertools.combinations(range(NCHILD), 2)])
        vs_base = np.mean([barrier(w, base) for w in ws])
        out.append(dict(pulse=pulse_opt, lr=pulse_lr, t=t, K=K, among=among, vs_base=vs_base, steps=float(np.mean(ends)),
                        loss_t=loss_at(model, trunk[t], *mon), moved_t=(trunk[t] - init).norm().item(), base_lr=BASE_LR,
                        warmup=cs.WARMUP, base_steps=end_step,
                        dist_base=float(np.mean([(w - base).norm().item() for w in ws]))))
        print(f"[{time.time()-t0:5.0f}s] pulse {pulse_opt} lr {pulse_lr} t {t:4d} K {K:3d}: barrier among children {among:.3f} "
              f"vs unpulsed {vs_base:.3f} dist to unpulsed {out[-1]['dist_base']:5.1f} end {np.mean(ends):.0f}", flush=True)
        torch.save(out, f"explore/out/pulse{TAG}_{pulse_opt}_{pulse_lr}.pt")
