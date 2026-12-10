"""When does training commit to a basin? Five experiments on small CIFAR-10 networks.

Every run starts from one shared initialization and stops when the train loss first reaches
a common end loss. Two destinations are in the same basin if the loss has no barrier on the
straight line between their weights.

lr      Every optimizer over a grid of learning rates, with several data orders each. Shows
        the LR above which the data order starts to decide the basin, and how the
        destinations of different (optimizer, LR) pairs relate to each other.
warmup  Every optimizer at its fastest LR (taken from the results of `lr`), for several
        lengths of the LR warmup. Shows whether a warmup makes the basin independent of the
        data order, by keeping the steps small while the basin is still easily changed.
pulse   SGD all the way, except for a pulse of a few steps of another optimizer that starts
        at a given step. The pulsed runs share the SGD run up to the pulse and then each get
        their own data order. Shows until when a temporary switch still changes the basin.
        Here and below, an optimizer that takes over ramps its LR over its first steps
        (cnn_switch.ramped), so that a pulse is not also a restart at full LR from empty state.
kick    Why a late pulse has no effect: because it moves the weights less, or because the
        same move matters less? Compares a pulse at each step with the weight change of the
        earliest pulse added at that step, and with random noise of the same size.
radius  How large a kick the basin tolerates at each step: the size at which a kick, in the
        direction of an early pulse's effect or in a random one, starts to change the basin.
"""
import argparse
import copy
import itertools
import json
import os
from dataclasses import dataclass
from statistics import fmean
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cnn_switch as cs
from .compare import js_top1
from .train import make_optimizer

N_ORDERS = 3  # data orders per condition
LR_GRID = {  # LRs at which a network never reaches the end loss are left out of its results
    "sgd": (0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.15, 0.2),
    "adam": (3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4.5e-3, 6e-3, 9e-3, 1.2e-2),
    "lion": (5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 4.5e-4, 6e-4, 9e-4, 1.2e-3),
    "muon": (1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 4.5e-2),
}
WARMUPS = (1, 40, 160, 640, 2560)  # for `warmup`: steps of linear LR warmup (160 everywhere else)
SGD_LR = 0.03  # of the SGD run in `pulse`, `kick` and `radius`: its basin (nearly) ignores the data order
PULSE_LENGTHS = (25, 100, 400)
KICK_LENGTH = 100  # for `kick` and `radius`: steps of the pulse whose effect is measured
RADIUS_BARRIER = 0.05  # for `radius`: barrier (nats) above which a kick counts as changing the basin


def make_mlp():
    """Two hidden layers of 256 ReLU units, 855k parameters."""
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 10))


class TinyViT(nn.Module):
    """Vision transformer on 4x4 patches: 2 pre-norm blocks of width 64 with 4 heads,
    mean-pooled, 75k parameters. No dropout."""

    def __init__(self, width=64, patch=4):
        super().__init__()
        self.embed = nn.Conv2d(3, width, patch, stride=patch)
        self.pos = nn.Parameter(0.02 * torch.randn(1, (32 // patch) ** 2, width))
        block = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 10))

    def forward(self, x):
        tokens = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.blocks(tokens).mean(1))


class ResidualBlock(nn.Module):
    """Pre-activation residual block: 2 x (GroupNorm, ReLU, 3x3 conv)."""

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, c_in), nn.ReLU(), nn.Conv2d(c_in, c_out, 3, stride, padding=1, bias=False),
            nn.GroupNorm(8, c_out), nn.ReLU(), nn.Conv2d(c_out, c_out, 3, padding=1, bias=False))
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, stride, bias=False)

    def forward(self, x):
        return self.skip(x) + self.body(x)


def make_resnet():
    """3x3 stem, residual blocks of 16, 32 and 64 channels (the last two halve the resolution),
    global average pooling and a linear classifier, 78k parameters."""
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), ResidualBlock(16, 16, 1), ResidualBlock(16, 32, 2),
                         ResidualBlock(32, 64, 2), nn.GroupNorm(8, 64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(64, 10))


@dataclass(frozen=True)
class Setup:
    make_model: Callable
    end_loss: float
    pulse_lrs: dict  # optimizer -> LR of its pulse: one at which its basin depends on the data order
    pulse_starts: tuple


SETUPS = {
    "cnn": Setup(cs.make_cnn, end_loss=0.5, pulse_lrs={"sgd": 0.1, "adam": 3e-3, "lion": 3e-4, "muon": 1.5e-2},
                 pulse_starts=(0, 50, 100, 200, 400, 800, 1600)),
    "mlp": Setup(make_mlp, end_loss=1.2, pulse_lrs={"sgd": 0.08, "adam": 2e-3, "lion": 2e-4, "muon": 2e-2},
                 pulse_starts=(0, 25, 50, 100, 200, 400, 800)),
    "vit": Setup(TinyViT, end_loss=1.2, pulse_lrs={"sgd": 0.1, "adam": 6e-3, "lion": 3e-4, "muon": 1.5e-2},
                 pulse_starts=(0, 50, 100, 200, 400, 800, 1600)),
    "resnet": Setup(make_resnet, end_loss=0.9, pulse_lrs={"sgd": 0.1, "adam": 6e-3, "lion": 3e-4, "muon": 1.5e-2},
                    pulse_starts=(0, 50, 100, 200, 400, 800, 1600)),
}


def flat(weights):
    return torch.cat([w.flatten() for w in weights.values()])


def run_lr(setup, data, model, init):
    runs, soups = [], []
    for opt_name, lrs in LR_GRID.items():
        for lr in lrs:
            at_lr = []
            for seed in range(N_ORDERS):
                model.load_state_dict(init)
                reached = cs.train(model, opt_name, lr, data, seed, 0, [setup.end_loss])
                if not reached:
                    print(f"{opt_name:5s} lr {lr:<7g} seed {seed}: end loss not reached, LR left out", flush=True)
                    break
                [(steps, weights)] = reached
                model.load_state_dict(weights)
                logp, test_loss, _ = cs.evaluate(model, *data["test"])
                at_lr.append({"opt": opt_name, "lr": lr, "seed": seed, "steps": steps, "test_loss": test_loss,
                              "weights": weights, "from_init": flat(weights) - flat(init), "logp": logp.cpu().numpy()})
                print(f"{opt_name:5s} lr {lr:<7g} seed {seed}: {steps:5d} steps, test loss {test_loss:.3f}", flush=True)
            else:
                runs += at_lr
                # the "soup": one model with the average weights of the runs at this LR
                model.load_state_dict({k: torch.stack([r["weights"][k] for r in at_lr]).mean(0) for k in init})
                soups.append({"opt": opt_name, "lr": lr, "test_loss": cs.evaluate(model, *data["test"])[1]})

    pairs = []  # all pairs of runs with different data orders
    for a, b in itertools.combinations(runs, 2):
        if a["seed"] != b["seed"]:
            pairs.append({"a": [a["opt"], a["lr"]], "b": [b["opt"], b["lr"]],
                          "barrier": cs.barrier(model, a["weights"], b["weights"], *data["monitor"]),
                          "js": js_top1(a["logp"], b["logp"])[0],
                          # cosine of the angle at the init between the two destinations
                          "cos": F.cosine_similarity(a["from_init"], b["from_init"], dim=0).item()})
    keep = ("opt", "lr", "seed", "steps", "test_loss")
    return {"runs": [{k: r[k] for k in keep} for r in runs], "soups": soups, "pairs": pairs}


def run_warmup(setup, data, model, init, lr_results):
    with open(lr_results) as f:
        runs = json.load(f)["runs"]
    rows = []
    for opt_name in LR_GRID:
        # the LR at which the optimizer reaches the end loss in the fewest steps
        mean_steps = {lr: fmean(r["steps"] for r in runs if (r["opt"], r["lr"]) == (opt_name, lr))
                      for lr in {r["lr"] for r in runs if r["opt"] == opt_name}}
        lr = min(mean_steps, key=mean_steps.get)
        for warmup in WARMUPS:
            ends = []
            for seed in range(N_ORDERS):
                model.load_state_dict(init)
                [end] = cs.train(model, opt_name, lr, data, seed, 0, [setup.end_loss], warmup)
                ends.append(end)
            rows.append({"opt": opt_name, "lr": lr, "warmup": warmup, "steps": [step for step, _ in ends],
                         "barrier": [cs.barrier(model, a, b, *data["monitor"])
                                     for (_, a), (_, b) in itertools.combinations(ends, 2)]})
            print(f"{opt_name:5s} lr {lr:<7g} warmup {warmup:4d}: {fmean(rows[-1]['steps']):5.0f} steps, "
                  f"barrier between data orders {fmean(rows[-1]['barrier']):.3f}", flush=True)
    return rows


def sgd_run(setup, data, model, init):
    """The unpulsed SGD run: its destination, and its weights at every pulse start."""
    model.load_state_dict(init)
    opt = make_optimizer("sgd", model.parameters(), SGD_LR, wd=0.0)
    at_start = {}
    for step in range(max(setup.pulse_starts) + 1):
        if step in setup.pulse_starts:
            at_start[step] = copy.deepcopy(model.state_dict())
        cs.train_step(model, opt, cs.warmed_up(SGD_LR, step), data, 0, step)
    model.load_state_dict(init)
    [(_, destination)] = cs.train(model, "sgd", SGD_LR, data, 0, 0, [setup.end_loss])
    return destination, at_start


def run_steps(model, data, opt_name, lr_at, start, length, seed):
    """`length` steps of a new optimizer from global step `start`, at LR lr_at(step), ramped
    over its first steps."""
    opt = make_optimizer(opt_name, model.parameters(), lr_at(start), wd=0.0)
    for step in range(start, start + length):
        cs.train_step(model, opt, cs.ramped(lr_at(step), step - start), data, seed, step)


def pulsed_run(setup, data, model, weights, opt_name, start, length, seed):
    """From the SGD run's weights at step `start`: `length` steps of `opt_name` at its full
    LR, then SGD to the end loss. Returns (final step, destination)."""
    model.load_state_dict(weights)
    if length:
        run_steps(model, data, opt_name, lambda step: setup.pulse_lrs[opt_name], start, length, seed)
    [end] = cs.train(model, "sgd", SGD_LR, data, seed, start + length, [setup.end_loss])
    return end


def run_pulse(setup, data, model, init):
    unpulsed, at_start = sgd_run(setup, data, model, init)
    model.load_state_dict(unpulsed)
    unpulsed_logp = cs.evaluate(model, *data["test"])[0].cpu().numpy()
    # (None, 0) is the control: no pulse, only a new data order from `start` on
    pulses = [(None, 0)] + [(opt_name, length) for opt_name in setup.pulse_lrs for length in PULSE_LENGTHS]
    rows = []
    for start, (opt_name, length) in itertools.product(setup.pulse_starts, pulses):
        ends = [pulsed_run(setup, data, model, at_start[start], opt_name, start, length, seed=1 + child)
                for child in range(N_ORDERS)]
        children = [weights for _, weights in ends]
        row = {"pulse": opt_name, "start": start, "length": length, "steps": [step for step, _ in ends],
               "vs_unpulsed": [cs.barrier(model, w, unpulsed, *data["monitor"]) for w in children],
               "among_children": [cs.barrier(model, a, b, *data["monitor"])
                                  for a, b in itertools.combinations(children, 2)],
               # cosine of the angle at the init between a child and the unpulsed destination
               "cos_vs_unpulsed": [F.cosine_similarity(flat(w) - flat(init), flat(unpulsed) - flat(init), dim=0).item()
                                   for w in children],
               "test_loss": [], "js_vs_unpulsed": []}
        for weights in children:  # the same comparison in function space
            model.load_state_dict(weights)
            logp, test_loss, _ = cs.evaluate(model, *data["test"])
            row["test_loss"].append(test_loss)
            row["js_vs_unpulsed"].append(js_top1(logp.cpu().numpy(), unpulsed_logp)[0])
        rows.append(row)
        print(f"start {start:4d} pulse {str(opt_name):5s} x {length:3d}: vs unpulsed barrier "
              f"{fmean(row['vs_unpulsed']):.3f} JS {fmean(row['js_vs_unpulsed']):.3f}, barrier among children "
              f"{fmean(row['among_children']):.3f}, test loss {fmean(row['test_loss']):.3f}", flush=True)
    return rows


def after_pulse(setup, data, model, weights, opt_name, start, seed):
    """Weights KICK_LENGTH steps after `weights` (of the SGD run at step `start`): steps of
    a pulse of `opt_name`, or of SGD with new state for None."""
    model.load_state_dict(weights)
    if opt_name:
        run_steps(model, data, opt_name, lambda step: setup.pulse_lrs[opt_name], start, KICK_LENGTH, seed)
    else:
        run_steps(model, data, "sgd", lambda step: cs.warmed_up(SGD_LR, step), start, KICK_LENGTH, seed)
    return copy.deepcopy(model.state_dict())


def barrier_from(setup, data, model, weights, start, seed, unpulsed):
    """Barrier between the unpulsed destination and the one SGD reaches from `weights`,
    which are a kicked version of the SGD run's weights at step `start` + KICK_LENGTH."""
    model.load_state_dict(weights)
    [(_, destination)] = cs.train(model, "sgd", SGD_LR, data, seed, start + KICK_LENGTH, [setup.end_loss])
    return cs.barrier(model, destination, unpulsed, *data["monitor"])


def same_size_noise(kick):
    """Gaussian noise with the norm of `kick` in every parameter tensor."""
    noise = {k: torch.randn_like(v) for k, v in kick.items()}
    return {k: n * kick[k].norm() / n.norm() for k, n in noise.items()}


def run_kick(setup, data, model, init):
    unpulsed, at_start = sgd_run(setup, data, model, init)
    starts = setup.pulse_starts
    rows = []
    for opt_name, seed in itertools.product(setup.pulse_lrs, range(1, N_ORDERS + 1)):
        sgd = {start: after_pulse(setup, data, model, at_start[start], None, start, seed) for start in starts}
        pulsed = {start: after_pulse(setup, data, model, at_start[start], opt_name, start, seed) for start in starts}
        # what a pulse at `start` changes, beyond what SGD does over the same steps
        effect = {start: {k: pulsed[start][k] - sgd[start][k] for k in init} for start in starts}
        for start in starts:
            kicks = {"native": effect[start],
                     "transplant": effect[starts[0]],  # the earliest pulse's effect, applied at `start`
                     "random": same_size_noise(effect[starts[0]])}
            row = {"pulse": opt_name, "start": start, "seed": seed, "size": flat(effect[start]).norm().item()}
            for name, kick in kicks.items():
                kicked = {k: sgd[start][k] + kick[k] for k in init}
                row[name] = barrier_from(setup, data, model, kicked, start, seed, unpulsed)
            rows.append(row)
            print(f"pulse {opt_name:5s} seed {seed} start {start:4d}: size {row['size']:5.1f}, barrier native "
                  f"{row['native']:.3f}, transplant {row['transplant']:.3f}, random {row['random']:.3f}", flush=True)
    return rows


def critical_scale(changes_basin):
    """The scale at which changes_basin(scale) turns true: doubling from 1 (to at most 64),
    then 5 bisections."""
    low, high = 0.0, 1.0
    while high < 64 and not changes_basin(high):
        low, high = high, 2 * high
    for _ in range(5):
        mid = (low + high) / 2
        low, high = (low, mid) if changes_basin(mid) else (mid, high)
    return (low + high) / 2


def run_radius(setup, data, model, init):
    unpulsed, at_start = sgd_run(setup, data, model, init)
    first = setup.pulse_starts[0]
    rows = []
    for seed in range(1, N_ORDERS + 1):
        sgd_first = after_pulse(setup, data, model, at_start[first], None, first, seed)
        pulsed_first = after_pulse(setup, data, model, at_start[first], "sgd", first, seed)
        # two directions to kick in: the effect of the earliest SGD pulse, and noise of its size
        pulse = {k: pulsed_first[k] - sgd_first[k] for k in init}
        directions = {"pulse": pulse, "random": same_size_noise(pulse)}
        for start, (direction, kick) in itertools.product(setup.pulse_starts, directions.items()):
            sgd = after_pulse(setup, data, model, at_start[start], None, start, seed)

            def changes_basin(scale):
                kicked = {k: sgd[k] + scale * kick[k] for k in init}
                return barrier_from(setup, data, model, kicked, start, seed, unpulsed) > RADIUS_BARRIER

            rows.append({"seed": seed, "start": start, "direction": direction,
                         "moved": (flat(at_start[start]) - flat(init)).norm().item(),  # by the SGD run, from the init
                         "radius": critical_scale(changes_basin) * flat(kick).norm().item()})
            print(f"seed {seed} start {start:4d}, moved {rows[-1]['moved']:5.2f} from the init: tolerates a kick of "
                  f"{rows[-1]['radius']:5.2f} in the {direction} direction", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["lr", "warmup", "pulse", "kick", "radius"])
    ap.add_argument("--arch", default="cnn", choices=list(SETUPS))
    ap.add_argument("--init_seed", type=int, default=0, help="seed of the shared initialization")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--out", default="results/basin")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    setup = SETUPS[a.arch]
    data = cs.load_cifar(a.data, a.device)
    torch.manual_seed(a.init_seed)
    model = setup.make_model().to(a.device)
    init = copy.deepcopy(model.state_dict())  # shared by all runs
    suffix = f"_init{a.init_seed}" if a.init_seed else ""
    if a.experiment == "warmup":
        result = run_warmup(setup, data, model, init, os.path.join(a.out, f"{a.arch}_lr{suffix}.json"))
    else:
        run = {"lr": run_lr, "pulse": run_pulse, "kick": run_kick, "radius": run_radius}[a.experiment]
        result = run(setup, data, model, init)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.arch}_{a.experiment}{suffix}.json"), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
