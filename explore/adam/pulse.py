"""Why do Adam's pulses change the basin for so long? The pulse experiment of basin.py with
variants of the Adam pulse, each a 100-step pulse in the SGD run followed by SGD to the end loss:

adam         fresh state, full LR from the first step (as basin.py did before it ramped the LR)
adam_warm    the state has followed the SGD run up to the pulse, so there is no cold start
adam_ramp    fresh state, LR raised linearly over the first steps of the pulse (50, or the
             number in the environment variable RAMP)
adam_lr/3    fresh state, a third of the LR
adam_tensor  fresh state, one second moment per tensor instead of per coordinate
adam_burn    the state has seen 100 batches at the weights where the pulse starts

    python -m explore.adam.pulse cnn 3 100 400      # architecture, children, pulse starts

The variants to run can be given in the environment variable VARIANTS, separated by commas. The
SGD that takes over after the pulse started at full LR for out/adam_pulse_*.log, was itself
burned in for out/adam_burn_*.log and ramps its LR (cnn_switch.ramped) for out/adam_ramp*.log.
"""
import json
import os
import sys
from statistics import fmean

import torch
import torch.nn.functional as F

from p46 import cnn_switch as cs
from p46.alternate import update_state
from p46.basin import SETUPS, SGD_LR, sgd_run
from p46.train import make_optimizer

from .common import Adam, flat

LENGTH, RAMP, BURN_IN = 100, int(os.environ.get("RAMP", 50)), 100
cs.RAMP = int(os.environ.get("RAMP", cs.RAMP))  # also of the SGD that takes over after the pulse
VARIANTS = {  # name: (LR factor, state, LR ramp, one second moment per tensor)
    "adam": (1, None, False, False),
    "adam_warm": (1, "followed", False, False),
    "adam_ramp": (1, None, True, False),
    "adam_lr/3": (1 / 3, None, False, False),
    "adam_tensor": (1, None, False, True),
    "adam_burn": (1, "burn-in", False, False),
}


def warm_state(model, data, init, start, lr):
    """The state of an Adam that has seen every gradient of the SGD run up to `start`
    without moving the weights. Leaves the model at the SGD run's weights at `start`."""
    model.load_state_dict(init)
    sgd = make_optimizer("sgd", model.parameters(), SGD_LR, wd=0.0)
    adam = Adam(model.parameters(), lr)
    for step in range(start):
        cs.train_step(model, sgd, cs.warmed_up(SGD_LR, step), data, 0, step)
        update_state(model, adam)
    return adam.state_dict()


def main():
    arch, children, starts = sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3:]]
    setup = SETUPS[arch]
    data = cs.load_cifar("data/cifar10", "cuda")
    torch.manual_seed(0)
    model = setup.make_model().cuda()
    init = {k: v.clone() for k, v in model.state_dict().items()}
    unpulsed, at_start = sgd_run(setup, data, model, init)
    model.load_state_dict(init)
    init_vec = flat(model)
    model.load_state_dict(unpulsed)
    unpulsed_vec = flat(model)

    rows = []
    for start in starts:
        for name in os.environ.get("VARIANTS", ",".join(VARIANTS)).split(","):
            factor, warm, ramp, per_tensor = VARIANTS[name]
            lr = factor * setup.pulse_lrs["adam"]
            state = warm_state(model, data, init, start, lr) if warm == "followed" else None
            row = {"arch": arch, "start": start, "variant": name, "size": [], "early_size": [], "loss_after": [],
                   "steps": [], "barrier": [], "cos": [], "test_loss": []}
            for seed in range(1, 1 + children):
                model.load_state_dict(at_start[start])
                before = flat(model)
                opt = Adam(model.parameters(), lr, per_tensor=per_tensor)
                if warm == "followed":
                    opt.load_state_dict(state)
                if warm == "burn-in":
                    for i in range(1, BURN_IN + 1):  # batches that no training step uses
                        cs.train_step(model, opt, 0.0, data, seed, -i)
                for step in range(start, start + LENGTH):
                    scale = min(1.0, (step - start + 1) / RAMP) if ramp else 1.0
                    cs.train_step(model, opt, scale * lr, data, seed, step)
                    if step == start + 9:
                        row["early_size"].append((flat(model) - before).norm().item())
                row["size"].append((flat(model) - before).norm().item())
                row["loss_after"].append(cs.evaluate(model, *data["monitor"])[1])
                reached = cs.train(model, "sgd", SGD_LR, data, seed, start + LENGTH, [setup.end_loss])
                if not reached:
                    print(f"start {start} {name} seed {seed}: end loss not reached", flush=True)
                    continue
                [(steps, weights)] = reached
                model.load_state_dict(weights)
                row["steps"].append(steps)
                row["barrier"].append(cs.barrier(model, weights, unpulsed, *data["monitor"]))
                model.load_state_dict(weights)
                row["cos"].append(F.cosine_similarity(flat(model) - init_vec, unpulsed_vec - init_vec, dim=0).item())
                row["test_loss"].append(cs.evaluate(model, *data["test"])[2 - 1])
            rows.append(row)
            print(f"{arch} start {start:4d} {name:11s}: size {fmean(row['size']):5.2f} (first 10 steps "
                  f"{fmean(row['early_size']):4.2f}), loss after pulse {fmean(row['loss_after']):.2f}, "
                  f"steps {fmean(row['steps']):5.0f}, barrier {fmean(row['barrier']):.3f}, cos {fmean(row['cos']):.2f}, "
                  f"test loss {fmean(row['test_loss']):.3f}", flush=True)
            os.makedirs("explore/adam/out", exist_ok=True)
            with open(f"explore/adam/out/pulse_{arch}{os.environ.get('TAG', '')}.json", "w") as f:
                json.dump(rows, f)


if __name__ == "__main__":
    main()
