"""Shared helpers for exploration scripts."""
import glob
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import p46.cnn_switch as cs
from . import arch  # noqa: F401 (selects the architecture)

DEV = "cuda"
OPTS = ["sgd", "adam", "lion", "muon"]


def flat(w):
    return torch.cat([v.reshape(-1) for v in w.values()])


def load(pattern="explore/out/seed*.pt"):
    """runs (list of dicts without tensors), W [R, P], logp [R, N, 10], trunks, Wt, init."""
    D = [torch.load(f) for f in sorted(glob.glob(pattern))]
    runs = [r for d in D for r in d["runs"]]
    trunks = [t for d in D for t in d["trunks"]]
    W = torch.stack([flat(r.pop("w")) for r in runs])
    logp = torch.stack([r.pop("logp") for r in runs])
    Wt = torch.stack([flat(t.pop("w")) for t in trunks])
    return runs, W, logp, trunks, Wt, flat(D[0]["init"])


def model_and_data(n_monitor=2000, n_test=2000):
    data = cs.load_cifar("data/cifar10", DEV)
    model = cs.make_cnn().to(DEV)
    xm, ym = data["monitor"]
    xt, yt = data["test"]
    return model, data, (xm[:n_monitor], ym[:n_monitor]), (xt[:n_test], yt[:n_test])


@torch.no_grad()
def loss_at(model, vec, x, y):
    vector_to_parameters(vec.to(DEV), model.parameters())
    return F.cross_entropy(torch.cat([model(xb) for xb in x.split(1000)]), y).item()


def shapes():
    return [(k, tuple(v.shape)) for k, v in cs.make_cnn().state_dict().items()]
