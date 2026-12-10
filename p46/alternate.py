"""Two optimizers that take turns, one step each, on a small CIFAR-10 CNN.

Each optimizer keeps its own state (momentum, second moments) between its turns, so at every
step the acting optimizer continues from the state it had two steps earlier and never sees
the gradients of the other's steps. Both use their own learning rate from LRS, times a
common --lr_scale. As everywhere in cnn_switch.py, all runs share one
initialization, the batch at a step depends only on the data order and the step, and a run
stops when the train loss first reaches END_LOSS.

A schedule is the tuple of optimizers that take turns:
(A,)     A alone: the usual run.
(A, B)   A takes the even steps and B the odd ones.
(A, A)   two separate instances of A take turns. This is the control for the stale state:
         nothing changes but that each instance sees every other gradient.

With --see_all, every optimizer updates its state on every step and only the one whose turn
it is moves the weights, so the states are never stale.

Output: the train-loss curve of every run, the cosine between its consecutive weight updates
(negative when each step undoes part of the one before) and, for those that reach END_LOSS, the steps and
test loss, and for all pairs of them the loss barrier between their weights, the JS
divergence of their test predictions and the cosine of the angle between them at the init.
"""
import argparse
import copy
import itertools
import json
import os

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from . import cnn_switch as cs
from .basin import flat
from .compare import js_top1
from .train import make_optimizer

# The fastest LRs in a coarse sweep (results/cnn_switch/lr_sweep.txt).
LRS = {"sgd": 0.03, "adam": 3e-3, "lion": 3e-4, "muon": 1e-2}
SCHEDULES = [(a,) for a in LRS] + list(itertools.product(LRS, repeat=2))
CURVE_EVERY = 100  # steps between the points of the stored train-loss curve


@torch.no_grad()
def update_state(model, opt):
    """Let `opt` see the current gradients without moving the weights."""
    weights = [p.clone() for p in model.parameters()]
    opt.step()
    for p, w in zip(model.parameters(), weights):
        p.copy_(w)


def train(model, schedule, lr_scale, see_all, data, seed):
    """Train `model` in place, the optimizers of `schedule` taking one step each in turn,
    until the train loss reaches END_LOSS or MAX_STEPS have passed. Returns the number of
    steps (None if END_LOSS was not reached) and, for every CURVE_EVERY steps, the train loss
    at their start and the mean cosine between consecutive weight updates."""
    lrs = [lr_scale * LRS[name] for name in schedule]
    opts = [make_optimizer(name, model.parameters(), lr, wd=0.0) for name, lr in zip(schedule, lrs)]
    losses, cosines, window, last_update = [], [], [], None
    for step in range(cs.MAX_STEPS):
        if step % cs.EVAL_EVERY == 0:
            loss = cs.evaluate(model, *data["monitor"])[1]
            if step % CURVE_EVERY == 0:
                losses.append(loss)
            if loss <= cs.END_LOSS:
                return step, losses, cosines
        turn = step % len(schedule)
        before = parameters_to_vector(model.parameters()).detach().clone()
        cs.train_step(model, opts[turn], cs.warmed_up(lrs[turn], step), data, seed, step)
        if see_all:
            for opt in opts[:turn] + opts[turn + 1:]:
                update_state(model, opt)
        update = parameters_to_vector(model.parameters()).detach() - before
        if last_update is not None:
            window.append(F.cosine_similarity(update, last_update, dim=0).item())
        last_update = update
        if (step + 1) % CURVE_EVERY == 0:
            cosines.append(sum(window) / len(window))
            window = []
    return None, losses, cosines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--out", default="results/alternate")
    ap.add_argument("--seeds", type=int, default=3, help="number of data-order seeds")
    ap.add_argument("--lr_scale", type=float, default=1.0, help="factor on every optimizer's learning rate")
    ap.add_argument("--see_all", action="store_true", help="every optimizer's state sees every gradient")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = cs.load_cifar(a.data, a.device)
    torch.manual_seed(0)
    model = cs.make_cnn().to(a.device)
    init = copy.deepcopy(model.state_dict())  # shared by all runs

    runs = []
    for seed in range(a.seeds):
        for schedule in SCHEDULES:
            model.load_state_dict(init)
            steps, losses, cosines = train(model, schedule, a.lr_scale, a.see_all, data, seed)
            logp, test_loss, test_acc = cs.evaluate(model, *data["test"])
            runs.append({"schedule": schedule, "seed": seed, "steps": steps, "losses": losses, "update_cos": cosines,
                         "test_loss": test_loss, "test_acc": test_acc, "weights": copy.deepcopy(model.state_dict()),
                         "logp": logp.cpu().numpy()})
            print(f"seed {seed} {'+'.join(schedule):9s}: {steps} steps, last train loss {losses[-1]:.3f}, "
                  f"update cosine {sum(cosines) / max(1, len(cosines)):+.2f}, test loss {test_loss:.3f} acc {test_acc:.3f}", flush=True)

    pairs = []  # all pairs of runs that reached the end loss
    for (i, x), (j, y) in itertools.combinations(enumerate(runs), 2):
        if x["steps"] is None or y["steps"] is None:
            continue
        pairs.append({"a": i, "b": j,  # indices into runs
                      "barrier": cs.barrier(model, x["weights"], y["weights"], *data["monitor"]),
                      "js": js_top1(x["logp"], y["logp"])[0],
                      "cos": F.cosine_similarity(flat(x["weights"]) - flat(init), flat(y["weights"]) - flat(init),
                                                 dim=0).item()})
    os.makedirs(a.out, exist_ok=True)
    keep = ("schedule", "seed", "steps", "losses", "update_cos", "test_loss", "test_acc")
    name = f"cnn_lr{a.lr_scale:g}{'_see_all' if a.see_all else ''}.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump({"runs": [{k: r[k] for k in keep} for r in runs], "pairs": pairs}, f)


if __name__ == "__main__":
    main()
