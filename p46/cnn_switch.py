"""Optimizer switching on a small CNN (CIFAR-10): does the destination depend more on the
optimizer that finishes training or on the starting point another optimizer handed it?

For every data-order seed and every start optimizer A, we train from one shared
initialization and snapshot the weights at each switch step. From every snapshot, every
finish optimizer B (with fresh optimizer state) trains the remaining steps on the same
batch stream and the same global LR schedule. A -> A is the control for resetting the
optimizer state. The unswitched runs are stored with switch == STEPS.

Each run's destination is stored as its log-probabilities on the test set
(final_logp.npy) next to its metadata (runs.json); cnn_switch_fig.py compares them.
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .train import lr_at, make_optimizer

STEPS = 4000
WARMUP = 160  # 4% of training, as in the transformer runs
BATCH = 128
CLIP = 1.0
SWITCH_STEPS = (400, 1200, 2400)
# Peak LRs: the best final validation loss in the --sweep grid below.
LRS = {"sgd": 0.03, "adam": 1e-3, "lion": 1e-4, "muon": 1e-3}
SWEEP = {
    "sgd": (0.01, 0.03, 0.1, 0.3),
    "adam": (3e-4, 1e-3, 3e-3, 1e-2),
    "lion": (3e-5, 1e-4, 3e-4, 1e-3),
    "muon": (3e-4, 1e-3, 3e-3, 1e-2),
}
N_VAL = 5000  # training images held out for the LR sweep


def load_cifar(root, device):
    """Normalized CIFAR-10 on `device`, as {"train" | "val" | "test": (images, labels)}."""
    from torchvision.datasets import CIFAR10

    def tensors(train):
        ds = CIFAR10(root, train=train, download=True)
        return torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255, torch.tensor(ds.targets)

    (x, y), (xt, yt) = tensors(True), tensors(False)
    mean, std = x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)
    x, xt = (x - mean) / std, (xt - mean) / std
    splits = {"train": (x[:-N_VAL], y[:-N_VAL]), "val": (x[-N_VAL:], y[-N_VAL:]), "test": (xt, yt)}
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


def train(model, opt_name, lr, data, seed, start=0, snapshot_at=()):
    """Train `model` in place over steps [start, STEPS) with a fresh optimizer.
    Returns {step: weights before that step} for the steps in `snapshot_at`."""
    x, y = data["train"]
    opt = make_optimizer(opt_name, model.parameters(), lr, wd=0.0)
    snapshots = {}
    for step in range(start, STEPS):
        if step in snapshot_at:
            snapshots[step] = copy.deepcopy(model.state_dict())
        for group in opt.param_groups:
            group["lr"] = lr_at(step, lr, WARMUP, STEPS)
        idx = batch_indices(seed, step, len(x)).to(x.device)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
    return snapshots


@torch.no_grad()
def evaluate(model, x, y):
    """Log-probabilities on x, and the loss and accuracy they give against y."""
    logp = torch.cat([F.log_softmax(model(xb), -1) for xb in x.split(1000)])
    return logp, F.nll_loss(logp, y).item(), (logp.argmax(1) == y).float().mean().item()


def sweep(model, init, data):
    """Print the final validation loss of unswitched runs over the LR grid."""
    for opt_name, lrs in SWEEP.items():
        for lr in lrs:
            model.load_state_dict(init)
            train(model, opt_name, lr, data, seed=0)
            _, loss, acc = evaluate(model, *data["val"])
            print(f"{opt_name:5s} lr {lr:<7g} val loss {loss:.4f} acc {acc:.4f}", flush=True)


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

    runs, logps = [], []

    def record(start, finish, switch, seed):
        _, train_loss, _ = evaluate(model, *data["train"])
        logp, test_loss, test_acc = evaluate(model, *data["test"])
        runs.append({"start": start, "finish": finish, "switch": switch, "seed": seed,
                     "train_loss": train_loss, "test_loss": test_loss, "test_acc": test_acc})
        logps.append(logp.cpu().numpy())
        print(f"seed {seed} {start:>5s} -> {finish:5s} at {switch:4d}: train {train_loss:.4f} "
              f"test {test_loss:.4f} acc {test_acc:.4f}", flush=True)

    for seed in range(a.seeds):
        for start in LRS:
            model.load_state_dict(init)
            snapshots = train(model, start, LRS[start], data, seed, snapshot_at=SWITCH_STEPS)
            record(start, start, STEPS, seed)
            for switch, weights in snapshots.items():
                for finish in LRS:
                    model.load_state_dict(weights)
                    train(model, finish, LRS[finish], data, seed, start=switch)
                    record(start, finish, switch, seed)

    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "final_logp.npy"), np.stack(logps))  # [run, test image, class]
    with open(os.path.join(a.out, "runs.json"), "w") as f:
        json.dump(runs, f, indent=1)


if __name__ == "__main__":
    main()
