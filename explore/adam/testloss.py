"""Why is the test loss higher after Adam at equal train loss (CNN)? Runs to train loss 0.5 as
in cnn_switch.py, recording along the way the loss on 10,000 training images that are not in
the monitor set and on the test set, for the weights and for their running average (EMA over
about 100 steps). Shows whether the gap is there at equal loss on fresh training images, how it
depends on the LR, and whether it sits in the jitter around the path (gone in the average, or
after lowering the LR for the last stretch) or in the path itself.

    python -m explore.adam.testloss
"""
import copy
import json
import os

import torch

from p46 import cnn_switch as cs

from .common import optimizer

SEEDS = 3
EMA = 0.99
RECORD_EVERY = 100
CONFIGS = {  # name: (optimizer, LR, LR after the monitor loss has reached 0.6)
    "sgd 0.03 (0.67x)": ("sgd", 0.03, None),
    "sgd 0.06 (1.33x)": ("sgd", 0.06, None),
    "lion 3e-4 (0.67x)": ("lion", 3e-4, None),
    "muon 5e-3 (0.5x)": ("muon", 5e-3, None),
    "muon 1e-2 (1x)": ("muon", 1e-2, None),
    "adam 1.5e-3 (0.5x)": ("adam", 1.5e-3, None),
    "adam 3e-3 (1x)": ("adam", 3e-3, None),
    "adam 3e-3, then 3e-4": ("adam", 3e-3, 3e-4),
    "adam_tensor 3e-3": ("adam_tensor", 3e-3, None),
}


def losses(model, data):
    x, y = data["train"]
    return [cs.evaluate(model, x[5000:15000], y[5000:15000])[1], cs.evaluate(model, *data["test"])[1]]


def run(model, init, data, name, lr, late_lr, seed):
    model.load_state_dict(init)
    average = copy.deepcopy(model)
    opt = optimizer(name, model.parameters(), lr)
    curve, curve_average = [], []
    for step in range(cs.MAX_STEPS):
        if step % cs.EVAL_EVERY == 0:
            monitor = cs.evaluate(model, *data["monitor"])[1]
            if late_lr and monitor <= 0.6:
                lr, late_lr = late_lr, None
            if monitor <= cs.END_LOSS:
                break
        if step % RECORD_EVERY == 0:
            curve.append(losses(model, data))
            curve_average.append(losses(average, data))
        cs.train_step(model, opt, cs.warmed_up(lr, step), data, seed, step)
        with torch.no_grad():
            for a, p in zip(average.parameters(), model.parameters()):
                a.lerp_(p, 1 - EMA)
    x, y = data["train"]
    return {"steps": step, "end": losses(model, data), "end_average": losses(average, data),
            "end_all_train": cs.evaluate(model, x, y)[1], "curve": curve, "curve_average": curve_average}


def main():
    data = cs.load_cifar("data/cifar10", "cuda")
    torch.manual_seed(0)
    model = cs.make_cnn().cuda()
    init = copy.deepcopy(model.state_dict())
    results = {}
    for label, (name, lr, late_lr) in CONFIGS.items():
        results[label] = [run(model, init, data, name, lr, late_lr, seed) for seed in range(SEEDS)]
        mean = lambda key, i=None: sum(r[key] if i is None else r[key][i] for r in results[label]) / SEEDS
        print(f"{label:22s}: {mean('steps'):5.0f} steps | weights: train {mean('end', 0):.3f} (all 50k "
              f"{mean('end_all_train'):.3f}) test {mean('end', 1):.3f} | average: train {mean('end_average', 0):.3f} "
              f"test {mean('end_average', 1):.3f}", flush=True)
        os.makedirs("explore/adam/out", exist_ok=True)
        with open("explore/adam/out/testloss_cnn.json", "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main()
