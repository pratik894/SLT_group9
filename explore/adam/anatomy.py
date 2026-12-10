"""What does a 100-step pulse do to the weights? For the SGD run of basin.py at a few steps,
the weight change of 100 steps of every optimizer: its size, its direction relative to what
SGD does over the same steps, and how much it changes the norm of every parameter tensor.

    python -m explore.adam.anatomy cnn
"""
import sys

import torch
import torch.nn.functional as F

from p46 import cnn_switch as cs
from p46.basin import SETUPS, SGD_LR, sgd_run

from .common import flat, optimizer

LENGTH = 100
STARTS = (0, 100, 1600)


def pulse(model, data, weights, name, lr_at, start):
    """Weights after LENGTH steps of a fresh `name` from `weights`, and the size of the
    change after the first 10 steps."""
    model.load_state_dict(weights)
    opt = optimizer(name, model.parameters(), lr_at(start))
    before = flat(model)
    for step in range(start, start + LENGTH):
        cs.train_step(model, opt, lr_at(step), data, 1, step)
        if step == start + 9:
            early = (flat(model) - before).norm().item()
    return {k: v.clone() for k, v in model.state_dict().items()}, early


def main():
    arch = sys.argv[1]
    setup = SETUPS[arch]
    data = cs.load_cifar("data/cifar10", "cuda")
    torch.manual_seed(0)
    model = setup.make_model().cuda()
    init = {k: v.clone() for k, v in model.state_dict().items()}
    _, at_start = sgd_run(setup, data, model, init)
    lrs = setup.pulse_lrs
    pulses = {"sgd_base": ("sgd", lambda step: cs.warmed_up(SGD_LR, step)),
              **{name: (name, lambda step, lr=lr: lr) for name, lr in lrs.items()},
              "adam_lr/3": ("adam", lambda step: lrs["adam"] / 3),
              "adam_tensor": ("adam_tensor", lambda step: lrs["adam"]),
              "adam_b2_999": ("adam_b2_999", lambda step: lrs["adam"])}
    names = [k for k, v in init.items()]
    for start in STARTS:
        w0 = at_start[start]
        vec0 = torch.cat([w0[k].flatten() for k in names])
        from_init = (vec0 - torch.cat([init[k].flatten() for k in names])).norm().item()
        print(f"\n=== {arch} start {start}: |w| {vec0.norm():.2f}, moved from init {from_init:.2f}")
        base = None
        for label, (name, lr_at) in pulses.items():
            w1, early = pulse(model, data, w0, name, lr_at, start)
            d = torch.cat([(w1[k] - w0[k]).flatten() for k in names])
            base = d if base is None else base
            model.load_state_dict(w1)
            loss = cs.evaluate(model, *data["monitor"])[1]
            growth = {k: (w1[k].norm() / w0[k].norm()).item() for k in names}
            rel = {k: ((w1[k] - w0[k]).norm() / w0[k].norm()).item() for k in names}
            most = sorted(names, key=lambda k: -rel[k])[:4]
            print(f"{label:12s} |d| {d.norm():6.2f} (first 10 steps {early:5.2f})  cos to sgd_base "
                  f"{F.cosine_similarity(d, base, dim=0):+.2f}  sign-likeness {d.abs().mean() / d.square().mean().sqrt():.2f}  "
                  f"|w| x{(vec0 + d).norm() / vec0.norm():.2f}  loss {loss:.2f}  norm growth: min x{min(growth.values()):.2f} "
                  f"max x{max(growth.values()):.2f}  | most changed: "
                  + ", ".join(f"{k} {rel[k]:.1f}" for k in most), flush=True)


if __name__ == "__main__":
    main()
