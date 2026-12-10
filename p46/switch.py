"""The optimizer-switching experiment of cnn_switch.py on the other architectures of basin.py.

The design is that of cnn_switch.py. What changes with the architecture is its end loss (from
basin.SETUPS), the losses at which the optimizer is switched (the same fractions of the way
from the loss at initialization to the end loss as for the CNN) and the LRs: as for the CNN,
half of the LR with the fewest steps to the end loss in the `lr` experiment of basin.py
(results/basin/{arch}_lr.json).

Outputs as cnn_switch.py, in {out}/{arch}/; compared by cnn_switch_fig.py.
"""
import argparse
import copy
import os

import torch

from . import cnn_switch as cs
from .basin import SETUPS

SWITCH_LOSSES = {"mlp": (1.9, 1.6, 1.4, 1.3), "vit": (1.9, 1.6, 1.4, 1.3), "resnet": (1.8, 1.5, 1.2, 1.0)}
LRS = {
    "mlp": {"sgd": 0.015, "adam": 5e-4, "lion": 5e-5, "muon": 5e-3},
    "vit": {"sgd": 0.0225, "adam": 1e-3, "lion": 4.5e-4, "muon": 2.5e-3},
    "resnet": {"sgd": 0.075, "adam": 4.5e-3, "lion": 6e-4, "muon": 7.5e-3},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(LRS))
    ap.add_argument("--seeds", type=int, default=5, help="number of data-order seeds")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--out", default="runs/switch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    setup = SETUPS[a.arch]
    data = cs.load_cifar(a.data, a.device)
    torch.manual_seed(0)
    model = setup.make_model().to(a.device)
    init = copy.deepcopy(model.state_dict())  # shared by all runs
    results = cs.experiment(model, init, data, LRS[a.arch], SWITCH_LOSSES[a.arch], setup.end_loss, a.seeds)
    cs.save(os.path.join(a.out, a.arch), *results)


if __name__ == "__main__":
    main()
