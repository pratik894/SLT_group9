"""Can a small learned controller make a mix of optimizers train, where taking turns fails?

The setup of p46/alternate.py with stale states and full learning rates: at every step one of
the four optimizers takes the step, and each keeps its own state, which only changes when it
acts. Who acts is decided by a policy:

sgd, adam, lion, muon   always that optimizer: the usual run, as a reference
random      a uniformly random optimizer at every step
predictor   with probability EPS a random optimizer, otherwise the one a small MLP rates best
blind       the predictor without its inputs, so all it can learn is a fixed preference

With "_switch" appended (random_switch, predictor_switch), the optimizer that took the last step
is excluded, so that the optimizer changes at every step.

The predictor itself is trained by Adam, or, with "self" prepended (selfpredictor), by the
optimizer it currently rates best for the network: it has its own instances of the four
optimizers at their usual learning rates, each with a state that only changes when it is the one
used. With "selfval" prepended (selfvalpredictor), it instead looks at the states of its own four
optimizers and uses the one it rates best for those. It only ever learns from the network's
steps, so its own states are inputs it was never trained on.

The predictor sees summaries of the four optimizer states (how long each has been idle, how
its momentum is aligned with the current gradient and with the last weight update, its size)
and outputs, for each optimizer, the predicted drop of the loss on a fixed probe set over the
next HORIZON steps if that optimizer takes this step. It is trained while the network trains,
by regression on the drop that followed the steps actually taken.

    python -m explore.predictor.run predictor 5 3 10000 4   # policy, horizon, data orders, step limit, LR factor

The LR factor multiplies the learning rates of the network's optimizers (not those with which
a "self" predictor trains itself).
"""
import copy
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

from p46 import cnn_switch as cs
from p46.alternate import LRS
from p46.train import make_optimizer

OPTS = list(LRS)
EPS = 0.1  # probability of a random optimizer under the predictor
N_PROBE = 1000  # monitor images on which the predictor's reward is measured
BUFFER, BATCH = 5000, 64  # replay buffer of the predictor and its batch size
WINDOW = 100  # steps per point of the stored curves
N_FEATURES = 5 * len(OPTS) + 3


def momentum(model, opt):
    """The first-moment state of `opt` as one vector (zeros before its first step)."""
    parts = []
    for p in model.parameters():
        state = opt.state.get(p, {})
        m = state.get("momentum_buffer", state.get("exp_avg"))
        parts.append((torch.zeros_like(p) if m is None else m).flatten())
    return torch.cat(parts)


def features(model, opts, grad, last_update, last_actor, idle, probe_loss, grad_norm):
    cos = lambda a, b: F.cosine_similarity(a, b, dim=0).item()
    out = []
    for i, opt in enumerate(opts):
        m = momentum(model, opt)
        size = math.log((m.norm().item() + 1e-12) / (grad.norm().item() + 1e-12))
        out += [math.log1p(idle[i]) / 5, cos(m, grad), cos(m, last_update), max(-5, min(5, size)) / 5,
                float(i == last_actor)]
    out += [probe_loss, max(-5, min(5, math.log(grad_norm + 1e-12))) / 5, cos(grad, last_update)]
    return torch.tensor(out, device=grad.device)


def run(model, policy, horizon, data, seed, lr_scale=1.0):
    """Train `model` in place until the train loss reaches END_LOSS, MAX_STEPS have passed or
    the loss is no longer finite."""
    device = next(model.parameters()).device
    lrs = [lr_scale * LRS[name] for name in OPTS]
    opts = [make_optimizer(name, model.parameters(), lr, wd=0.0) for name, lr in zip(OPTS, lrs)]
    learns = "predictor" in policy or policy == "blind"  # the other policies do not use the predictor
    rng = random.Random(seed)
    torch.manual_seed(1000 + seed)
    q = nn.Sequential(nn.Linear(N_FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                      nn.Linear(64, len(OPTS))).to(device)
    if policy.startswith("self"):  # one optimizer per choice; the predictor picks its own
        q_opts = [make_optimizer(name, q.parameters(), LRS[name], wd=0.0) for name in OPTS]
    else:
        q_opts = [torch.optim.Adam(q.parameters(), lr=1e-3)] * len(OPTS)
    buffer, pending = deque(maxlen=BUFFER), deque()  # (features, action, reward), (step, features, action, loss)
    (x, y), (px, py) = data["train"], (data["monitor"][0][:N_PROBE], data["monitor"][1][:N_PROBE])
    last_update = torch.zeros_like(parameters_to_vector(model.parameters()))
    last_actor, idle = -1, [0] * len(OPTS)
    q_update, q_actor, q_idle = torch.zeros_like(parameters_to_vector(q.parameters())), -1, [0] * len(OPTS)
    out = {"policy": policy, "horizon": horizon, "seed": seed, "steps": None, "diverged": False, "loss": [],
           "share": [], "switch_rate": [], "update_cos": [], "greedy_share": [], "q_loss": [], "own_share": [],
           "predictor_broke_at": None}  # own_share: the optimizers of the predictor's own steps
    counts, switches, cosines, greedy, q_losses = [0] * len(OPTS), 0, [], [0] * len(OPTS), []
    own_counts = [0] * len(OPTS)

    for step in range(cs.MAX_STEPS):
        if step % cs.EVAL_EVERY == 0:
            loss = cs.evaluate(model, *data["monitor"])[1]
            if step % WINDOW == 0:
                out["loss"].append(loss)
            if loss <= cs.END_LOSS:
                out["steps"] = step
                break
        with torch.no_grad():
            probe = F.cross_entropy(model(px), py).item()
        if not math.isfinite(probe):
            out["diverged"] = True
            break
        while pending and pending[0][0] + horizon <= step:
            _, f, a, start = pending.popleft()
            buffer.append((f, a, 100 * (math.log(start) - math.log(probe))))

        idx = cs.batch_indices(seed, step, len(x)).to(device)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[idx]), y[idx]).backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cs.CLIP).item()
        if not math.isfinite(grad_norm):
            out["diverged"] = True
            break
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        f = features(model, opts, grad, last_update, last_actor, idle, probe, grad_norm)
        if policy == "blind":
            f = torch.zeros_like(f)
        allowed = [i for i in range(len(OPTS)) if not (policy.endswith("_switch") and i == last_actor)]
        with torch.no_grad():
            values = q(f).tolist()
        best = max(allowed, key=values.__getitem__)
        greedy[best] += 1
        if policy in OPTS:
            actor = OPTS.index(policy)
        else:
            actor = rng.choice(allowed) if policy.startswith("random") or rng.random() < EPS else best

        for group in opts[actor].param_groups:
            group["lr"] = cs.warmed_up(lrs[actor], step)
        before = parameters_to_vector(model.parameters()).detach().clone()
        opts[actor].step()
        update = parameters_to_vector(model.parameters()).detach() - before
        cosines.append(F.cosine_similarity(update, last_update, dim=0).item())
        counts[actor] += 1
        switches += actor != last_actor
        idle = [0 if i == actor else n + 1 for i, n in enumerate(idle)]
        pending.append((step, f, actor, probe))
        last_update, last_actor = update, actor

        if learns and len(buffer) >= BATCH:
            fs, acts, rewards = zip(*rng.sample(buffer, BATCH))
            predicted = q(torch.stack(fs)).gather(1, torch.tensor(acts, device=device)[:, None])[:, 0]
            q_loss = F.huber_loss(predicted, torch.tensor(rewards, device=device))
            q.zero_grad(set_to_none=True)
            q_loss.backward()
            q_grad = torch.cat([p.grad.flatten() for p in q.parameters()])
            if not math.isfinite(q_grad.norm().item()):  # the predictor has diverged: it is left as it is
                out["predictor_broke_at"], learns = step, False
            else:
                own = best
                if policy.startswith("selfval"):
                    f_own = features(q, q_opts, q_grad, q_update, q_actor, q_idle, q_loss.item(),
                                     q_grad.norm().item())
                    with torch.no_grad():
                        own = q(f_own).argmax().item()
                q_before = parameters_to_vector(q.parameters()).detach().clone()
                q_opts[own].step()
                q_update, q_actor = parameters_to_vector(q.parameters()).detach() - q_before, own
                q_idle = [0 if i == own else n + 1 for i, n in enumerate(q_idle)]
                own_counts[own] += 1
                q_losses.append(q_loss.item())
        if (step + 1) % WINDOW == 0:
            out["share"].append([c / WINDOW for c in counts])
            out["greedy_share"].append([c / WINDOW for c in greedy])
            out["switch_rate"].append(switches / WINDOW)
            out["update_cos"].append(sum(cosines) / len(cosines))
            out["q_loss"].append(sum(q_losses) / len(q_losses) if q_losses else None)
            out["own_share"].append([c / max(1, sum(own_counts)) for c in own_counts])
            counts, switches, cosines, greedy, q_losses = [0] * len(OPTS), 0, [], [0] * len(OPTS), []
            own_counts = [0] * len(OPTS)

    out["last_loss"] = cs.evaluate(model, *data["monitor"])[1]
    out["test_loss"] = cs.evaluate(model, *data["test"])[1]
    return out


def main():
    policy, horizon, seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if len(sys.argv) > 4:
        cs.MAX_STEPS = int(sys.argv[4])  # 20,000 in alternate.py
    lr_scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    name = f"{policy}_h{horizon}" + ("" if lr_scale == 1 else f"_lr{lr_scale:g}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = cs.load_cifar("data/cifar10", device)
    torch.manual_seed(0)
    model = cs.make_cnn().to(device)
    init = copy.deepcopy(model.state_dict())  # the initialization of cnn_switch.py and alternate.py

    runs = []
    for seed in range(seeds):
        model.load_state_dict(init)
        r = run(model, policy, horizon, data, seed, lr_scale)
        runs.append(r)
        n = max(1, len(r["share"]))
        mean = lambda rows: [round(sum(row[i] for row in rows) / n, 2) for i in range(len(OPTS))]
        print(f"{name} seed {seed}: steps {r['steps']}, diverged {r['diverged']}, last train loss "
              f"{r['last_loss']:.3f}, test loss {r['test_loss']:.3f}, share {dict(zip(OPTS, mean(r['share'])))}, "
              f"switch rate {sum(r['switch_rate']) / n:.2f}, update cosine {sum(r['update_cos']) / n:+.2f}, "
              f"own share {dict(zip(OPTS, mean(r['own_share'])))}, predictor broke at {r['predictor_broke_at']}, "
              f"predictor loss {[round(l, 2) for l in r['q_loss'][::max(1, n // 5)] if l is not None]}", flush=True)
    os.makedirs("explore/predictor/out", exist_ok=True)
    with open(f"explore/predictor/out/{name}.json", "w") as f:
        json.dump(runs, f)


if __name__ == "__main__":
    main()
