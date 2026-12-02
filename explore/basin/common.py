import copy, json, os, sys, time
import torch
import p46.cnn_switch as cs
from p46 import basin
from p46.train import make_optimizer

def setup(arch):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    s = basin.SETUPS[arch]
    data = cs.load_cifar("data/cifar10", "cuda")
    torch.manual_seed(0)
    model = s.make_model().to("cuda")
    return s, data, model, copy.deepcopy(model.state_dict())

def add(w, d, scale=1.0):
    return {k: w[k] + scale * d[k] for k in w}

def sub(a, b):
    return {k: a[k] - b[k] for k in a}

def norm(d):
    return torch.sqrt(sum((v ** 2).sum() for v in d.values())).item()

def bar(model, a, b, data):
    return cs.barrier(model, a, b, *data["monitor"])

def test(model, w, data):
    model.load_state_dict(w)
    _, loss, acc = cs.evaluate(model, *data["test"])
    return loss, acc

def save(name, obj):
    os.makedirs("x2/out", exist_ok=True)
    json.dump(obj, open(f"x2/out/{name}.json", "w"))
