"""Displacement transplant. At each start step t of the unpulsed SGD run, compare three
perturbations followed by SGD to the end loss: (native) a 100-step pulse of optimizer o at t;
(transplant) adding the net displacement that the pulse at t=0 caused, relative to SGD over the
same 100 steps; (random) a Gaussian kick with the same per-tensor norms as that displacement.
Reports barrier to the unpulsed destination and the size of each displacement."""
import copy, sys
import torch
from .common import *

arch = sys.argv[1]
s, data, model, init = setup(arch)
unpulsed, at_start = basin.sgd_run(s, data, model, init)
K, SEED = 100, 1
out = []

def after(weights, opt_name, lr, start, warm):
    """State after K steps of opt from `weights` at step `start` (data order SEED)."""
    model.load_state_dict(weights)
    opt = make_optimizer(opt_name, model.parameters(), lr, wd=0.0)
    for step in range(start, start + K):
        cs.train_step(model, opt, cs.warmed_up(lr, step) if warm else lr, data, SEED, step)
    return copy.deepcopy(model.state_dict())

def finish(weights, start):
    model.load_state_dict(weights)
    [(_, w)] = cs.train(model, "sgd", basin.SGD_LR, data, SEED, start, [s.end_loss])
    return w

for o in ("sgd", "muon", "adam"):
    lr = s.pulse_lrs[o]
    disp = {}
    for t in s.pulse_starts:
        sgd_after = after(at_start[t], "sgd", basin.SGD_LR, t, True)
        disp[t] = sub(after(at_start[t], o, lr, t, False), sgd_after)   # what the pulse did beyond SGD
    d0 = disp[0]
    g = torch.Generator(device="cuda").manual_seed(0)
    for t in s.pulse_starts:
        sgd_after = after(at_start[t], "sgd", basin.SGD_LR, t, True)
        rnd = {k: torch.randn(v.shape, device="cuda", generator=g) for k, v in d0.items()}
        rnd = {k: v * d0[k].norm() / v.norm() for k, v in rnd.items()}
        res = dict(arch=arch, pulse=o, t=t, moved=norm(sub(at_start[t], init)), native_size=norm(disp[t]), d0_size=norm(d0),
                   cos_native_d0=sum((disp[t][k] * d0[k]).sum() for k in d0).item() / (norm(disp[t]) * norm(d0)),
                   native=bar(model, finish(add(sgd_after, disp[t]), t + K), unpulsed, data),
                   transplant=bar(model, finish(add(sgd_after, d0), t + K), unpulsed, data),
                   transplant_half=bar(model, finish(add(sgd_after, d0, 0.5), t + K), unpulsed, data),
                   transplant_double=bar(model, finish(add(sgd_after, d0, 2.0), t + K), unpulsed, data),
                   random=bar(model, finish(add(sgd_after, rnd), t + K), unpulsed, data),
                   random_x3=bar(model, finish(add(sgd_after, rnd, 3.0), t + K), unpulsed, data))
        out.append(res)
        print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()), flush=True)
        save(f"kick_{arch}", out)
