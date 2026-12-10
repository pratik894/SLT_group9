"""Optimizer switching on a small CNN (CIFAR-10): does the destination depend more on the
optimizer that finishes training or on the starting point another optimizer handed it?

Everything is matched in loss rather than in steps, so that a slow optimizer is not
mistaken for a different destination. For every data-order seed and every start
optimizer A, we train from one shared initialization and snapshot the weights when the
train loss first reaches each level in SWITCH_LOSSES. From every snapshot, every finish
optimizer B trains until the train loss first reaches END_LOSS. B starts with new state
and raises its LR over its first RAMP steps: at full LR an optimizer with empty state
starts with oversized steps (see ramped). A -> A is the control for replacing the
optimizer state. Apart from the warmup and this ramp the LR is constant, so a late
finisher can move as fast as an early one. The unswitched runs (A alone, down to END_LOSS)
are stored with switch == END_LOSS.

Outputs, compared by cnn_switch_fig.py: runs.json (metadata of each run), final_logp.npy
(each destination's log-probabilities on the test set) and barrier.npy (height of the
loss barrier on the straight line between the weights of two destinations).
"""
import argparse
import copy
import itertools
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .train import make_optimizer

SWITCH_LOSSES = (1.6, 1.2, 0.9, 0.7)  # the loss at initialization is ln(10) = 2.3
END_LOSS = 0.5
MAX_STEPS = 20000  # per training segment
WARMUP = 160
RAMP = 20  # steps over which an optimizer that takes over in the middle of a run raises its LR
BATCH = 128
CLIP = 1.0
EVAL_EVERY = 20  # steps between measurements of the train loss
# Half of the LR with the fewest steps to END_LOSS in the `lr` experiment of basin.py
# (results/basin/cnn_lr.json). At the fastest LR itself the weights jitter so much that the
# test loss at equal train loss is raised, most of all for Adam.
LRS = {"sgd": 0.0225, "adam": 1.5e-3, "lion": 2.25e-4, "muon": 5e-3}
SWEEP = {
    "sgd": (0.01, 0.03, 0.1, 0.3),
    "adam": (3e-4, 1e-3, 3e-3, 1e-2),
    "lion": (3e-5, 1e-4, 3e-4, 1e-3),
    "muon": (1e-3, 3e-3, 1e-2, 3e-2),
}
N_MONITOR = 5000  # training images on which the train loss is measured
ALPHAS = torch.linspace(0, 1, 11)  # interpolation points for the loss barrier


def load_cifar(root, device):
    """Normalized CIFAR-10 on `device`, as {"train" | "monitor" | "test": (images, labels)}.
    "monitor" is a fixed subset of "train"."""
    from torchvision.datasets import CIFAR10

    def tensors(train):
        ds = CIFAR10(root, train=train, download=True)
        return torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255, torch.tensor(ds.targets)

    (x, y), (xt, yt) = tensors(True), tensors(False)
    mean, std = x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)
    x, xt = (x - mean) / std, (xt - mean) / std
    splits = {"train": (x, y), "monitor": (x[:N_MONITOR], y[:N_MONITOR]), "test": (xt, yt)}
    return {name: (images.to(device), labels.to(device)) for name, (images, labels) in splits.items()}


def make_cnn():
    """3 x (conv, ReLU, max-pool) and a linear classifier, 114k parameters. No normalization
    layers or dropout, so the batch order is the only source of randomness in training."""
    def block(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), nn.Flatten(), nn.Linear(128 * 4 * 4, 10))


def batch_indices(seed, step, n):
    """The batch at a step is a pure function of (seed, step), whatever the optimizer."""
    g = torch.Generator().manual_seed(1_000_003 * (seed + 1) + step)
    return torch.randint(n, (BATCH,), generator=g)


@torch.no_grad()
def evaluate(model, x, y):
    """Log-probabilities on x, and the loss and accuracy they give against y."""
    logp = torch.cat([F.log_softmax(model(xb), -1) for xb in x.split(1000)])
    return logp, F.nll_loss(logp, y).item(), (logp.argmax(1) == y).float().mean().item()


def warmed_up(lr, step, warmup=WARMUP):
    """The LR at a global step: linear warmup over `warmup` steps, then constant."""
    return lr * min(1.0, (step + 1) / warmup)


def train_step(model, opt, lr, data, seed, step):
    """One step of `opt` at learning rate `lr` on the batch of (seed, step)."""
    x, y = data["train"]
    for group in opt.param_groups:
        group["lr"] = lr
    idx = batch_indices(seed, step, len(x)).to(x.device)
    loss = F.cross_entropy(model(x[idx]), y[idx])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    opt.step()


def ramped(lr, steps_done):
    """The LR of an optimizer that has taken `steps_done` steps since it took over with empty
    state: raised linearly over RAMP steps. At full LR, Adam's bias correction would make its
    first steps of full size in every coordinate, which moves the weights as far in 10 steps
    as in the 90 after them and by itself can change the basin."""
    return lr * min(1.0, (steps_done + 1) / RAMP)


def train(model, opt_name, lr, data, seed, step, targets, warmup=WARMUP):
    """Train `model` in place from global step `step` with a new optimizer, until the train
    loss has reached every level in `targets` (decreasing) or MAX_STEPS have passed. An
    optimizer that takes over in the middle of a run (step > 0) ramps its LR. Returns
    [(step, weights)] at the first time each level was reached."""
    start = step
    opt = make_optimizer(opt_name, model.parameters(), lr, wd=0.0)
    reached = []
    for step in range(start, start + MAX_STEPS):
        if step % EVAL_EVERY == 0:
            loss = evaluate(model, *data["monitor"])[1]
            while len(reached) < len(targets) and loss <= targets[len(reached)]:
                reached.append((step, copy.deepcopy(model.state_dict())))
            if len(reached) == len(targets):
                break
        lr_now = warmed_up(lr, step, warmup)
        train_step(model, opt, ramped(lr_now, step - start) if start else lr_now, data, seed, step)
    return reached


def barrier(model, weights_a, weights_b, x, y):
    """Height of the loss barrier between two sets of weights: the largest amount by which
    the loss on the straight line between them exceeds the interpolated endpoint losses."""
    losses = []
    for alpha in ALPHAS:
        model.load_state_dict({k: torch.lerp(weights_a[k], weights_b[k], alpha.item()) for k in weights_a})
        losses.append(evaluate(model, x, y)[1])
    losses = torch.tensor(losses)
    return (losses - torch.lerp(losses[0], losses[-1], ALPHAS)).max().item()


def sweep(model, init, data):
    """Print the number of steps unswitched runs take to END_LOSS over the LR grid."""
    for opt_name, lrs in SWEEP.items():
        for lr in lrs:
            model.load_state_dict(init)
            reached = train(model, opt_name, lr, data, seed=0, step=0, targets=[END_LOSS])
            steps = f"{reached[0][0]} steps" if reached else "not reached"
            print(f"{opt_name:5s} lr {lr:<7g} train loss {END_LOSS}: {steps}", flush=True)


def experiment(model, init, data, lrs, switch_losses, end_loss, seeds):
    """The switching experiment from the weights `init`, with the optimizers and LRs of `lrs`.
    Returns the metadata of every run, the log-probabilities of its destination on the test
    set [run, test image, class] and the loss barriers between destinations that switched at
    the same loss [run, run]."""
    runs, logps, finals = [], [], []

    def record(start, finish, switch, seed, step, weights):
        model.load_state_dict(weights)
        _, train_loss, _ = evaluate(model, *data["monitor"])
        logp, test_loss, test_acc = evaluate(model, *data["test"])
        runs.append({"start": start, "finish": finish, "switch": switch, "seed": seed, "steps": step,
                     "train_loss": train_loss, "test_loss": test_loss, "test_acc": test_acc})
        logps.append(logp.cpu().numpy())
        finals.append(weights)
        print(f"seed {seed} {start:>5s} -> {finish:5s} at loss {switch}: {step:5d} steps, train {train_loss:.4f} "
              f"test {test_loss:.4f} acc {test_acc:.4f}", flush=True)

    for seed in range(seeds):
        for start in lrs:
            model.load_state_dict(init)
            reached = train(model, start, lrs[start], data, seed, 0, [*switch_losses, end_loss])
            if len(reached) <= len(switch_losses):
                print(f"seed {seed} {start:>5s}: end loss not reached, left out", flush=True)
                continue
            *snapshots, end = reached
            record(start, start, end_loss, seed, *end)
            for switch, (step, weights) in zip(switch_losses, snapshots, strict=True):
                for finish in lrs:
                    model.load_state_dict(weights)
                    reached = train(model, finish, lrs[finish], data, seed, step, [end_loss])
                    if reached:
                        record(start, finish, switch, seed, *reached[0])
                    else:
                        print(f"seed {seed} {start:>5s} -> {finish:5s} at loss {switch}: end loss not reached, "
                              f"left out", flush=True)

    barriers = np.full((len(runs), len(runs)), np.nan)
    for i, j in itertools.combinations(range(len(runs)), 2):
        if runs[i]["switch"] == runs[j]["switch"]:
            barriers[i, j] = barriers[j, i] = barrier(model, finals[i], finals[j], *data["monitor"])
    return runs, np.stack(logps), barriers


def save(out, runs, logps, barriers):
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "final_logp.npy"), logps)
    np.save(os.path.join(out, "barrier.npy"), barriers)
    with open(os.path.join(out, "runs.json"), "w") as f:
        json.dump(runs, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--out", default="runs/cnn_switch")
    ap.add_argument("--seeds", type=int, default=5, help="number of data-order seeds")
    ap.add_argument("--sweep", action="store_true", help="run the LR sweep instead of the experiment")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = load_cifar(a.data, a.device)
    torch.manual_seed(0)
    model = make_cnn().to(a.device)
    init = copy.deepcopy(model.state_dict())  # shared by all runs
    if a.sweep:
        return sweep(model, init, data)
    save(a.out, *experiment(model, init, data, LRS, SWITCH_LOSSES, END_LOSS, a.seeds))


if __name__ == "__main__":
    main()
