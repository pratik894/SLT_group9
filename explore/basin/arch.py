"""Select architecture / end loss for exploration scripts via env vars ARCH and END."""
import os

import torch.nn as nn

import p46.cnn_switch as cs

ARCH = os.environ.get("ARCH", "cnn")
END = float(os.environ.get("END", "0.5"))
if ARCH == "mlp":
    cs.make_cnn = lambda: nn.Sequential(nn.Flatten(), nn.Linear(3072, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                        nn.Linear(256, 10))
cs.WARMUP = int(os.environ.get("WARMUP", cs.WARMUP))
TAG = ("" if ARCH == "cnn" else f"_{ARCH}") + os.environ.get("VARIANT", "")
