"""The predictor of run.py with no network to train: all it trains is itself.

At every step the predictor computes the gradient of its own loss, looks at the states of its
own four optimizers (the same summaries as in run.py) and predicts, for each of them, how much
its own loss will drop over the next HORIZON steps if that optimizer takes this step. One of
them takes the step, and the drop that follows becomes a new training example. Its loss is the
error of these predictions on the examples collected so far; its drop is measured on all of
them. A policy decides who takes the step:

sgd, adam, lion, muon   always that optimizer
random                  a uniformly random optimizer
predictor               with probability EPS a random optimizer, otherwise the one rated best

    python -m explore.predictor.selfonly predictor 5 3 10000    # policy, horizon, runs, steps
"""
import json
import math
import os
import random
import sys
from collections import deque

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parameters_to_vector

from p46.alternate import LRS
from p46.train import make_optimizer

from .run import BATCH, BUFFER, EPS, N_FEATURES, OPTS, WINDOW, features

FLOOR = 1e-6  # of the loss inside the logarithm of the reward


def run(policy, horizon, seed, steps, device):
    rng = random.Random(seed)
    torch.manual_seed(1000 + seed)
    q = nn.Sequential(nn.Linear(N_FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                      nn.Linear(64, len(OPTS))).to(device)
    opts = [make_optimizer(name, q.parameters(), LRS[name], wd=0.0) for name in OPTS]
    # the examples: features, the optimizer that acted, the drop of the loss that followed. The first is a
    # made-up one (no features, no drop), without which there would be no loss to start from.
    fs = torch.zeros(BUFFER, N_FEATURES, device=device)
    acts = torch.zeros(BUFFER, dtype=torch.long, device=device)
    rewards = torch.zeros(BUFFER, device=device)
    n, pending = 1, deque()  # examples so far; (step, features, action, loss) of steps whose drop is not known yet

    def loss_on(rows):
        return F.huber_loss(q(fs[rows]).gather(1, acts[rows, None])[:, 0], rewards[rows])

    last_update = torch.zeros_like(parameters_to_vector(q.parameters()))
    last_actor, idle = -1, [0] * len(OPTS)
    out = {"policy": policy, "horizon": horizon, "seed": seed, "diverged": False, "loss": [], "share": [],
           "reward": [], "update_cos": []}
    counts, cosines, drops = [0] * len(OPTS), [], []
    for step in range(steps):
        with torch.no_grad():
            total = loss_on(torch.arange(min(n, BUFFER), device=device)).item()
        if not math.isfinite(total):
            out["diverged"] = True
            break
        while pending and pending[0][0] + horizon <= step:
            _, f, a, start = pending.popleft()
            drop = 100 * (math.log(max(start, FLOOR)) - math.log(max(total, FLOOR)))
            fs[n % BUFFER], acts[n % BUFFER], rewards[n % BUFFER] = f, a, drop
            n += 1
            drops.append(drop)

        rows = torch.tensor([rng.randrange(min(n, BUFFER)) for _ in range(BATCH)], device=device)
        q.zero_grad(set_to_none=True)
        loss_on(rows).backward()
        grad = torch.cat([p.grad.flatten() for p in q.parameters()])
        if not math.isfinite(grad.norm().item()):
            out["diverged"] = True
            break
        f = features(q, opts, grad, last_update, last_actor, idle, total, grad.norm().item())
        with torch.no_grad():
            best = q(f).argmax().item()
        if policy in OPTS:
            actor = OPTS.index(policy)
        else:
            actor = rng.randrange(len(OPTS)) if policy == "random" or rng.random() < EPS else best
        before = parameters_to_vector(q.parameters()).detach().clone()
        opts[actor].step()
        update = parameters_to_vector(q.parameters()).detach() - before
        cosines.append(F.cosine_similarity(update, last_update, dim=0).item())
        counts[actor] += 1
        idle = [0 if i == actor else k + 1 for i, k in enumerate(idle)]
        pending.append((step, f, actor, total))
        last_update, last_actor = update, actor

        if (step + 1) % WINDOW == 0:
            out["loss"].append(total)
            out["share"].append([c / WINDOW for c in counts])
            out["reward"].append(sum(drops) / max(1, len(drops)))
            out["update_cos"].append(sum(cosines) / len(cosines))
            counts, cosines, drops = [0] * len(OPTS), [], []
    out["steps_done"] = step + 1
    return out


def main():
    policy, horizon, seeds, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for seed in range(seeds):
        r = run(policy, horizon, seed, steps, device)
        runs.append(r)
        n = max(1, len(r["share"]))
        share = {name: round(sum(row[i] for row in r["share"]) / n, 2) for i, name in enumerate(OPTS)}
        tenth = max(1, n // 10)
        print(f"{policy} h{horizon} seed {seed}: {r['steps_done']} steps, diverged {r['diverged']}, loss in the first "
              f"tenth {sum(r['loss'][:tenth]) / tenth:.3g} and the last {sum(r['loss'][-tenth:]) / tenth:.3g}, "
              f"mean drop per step {sum(r['reward']) / n:+.3f}, share {share}, "
              f"update cosine {sum(r['update_cos']) / n:+.2f}", flush=True)
    os.makedirs("explore/predictor/out", exist_ok=True)
    with open(f"explore/predictor/out/selfonly_{policy}_h{horizon}.json", "w") as f:
        json.dump(runs, f)


if __name__ == "__main__":
    main()
