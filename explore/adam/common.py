"""Shared pieces of the exploratory scripts on why Adam is the outlier."""
import torch

from p46 import cnn_switch as cs
from p46.train import make_optimizer


class Adam(torch.optim.Optimizer):
    """Adam with bias correction. With per_tensor, every parameter tensor has a single second
    moment (the mean of its squared gradient), so that the step keeps the direction of the
    momentum within a tensor instead of equalizing its coordinates."""

    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8, per_tensor=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, per_tensor=per_tensor))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"], st["m"] = 0, torch.zeros_like(p)
                    st["v"] = torch.zeros((), device=p.device) if group["per_tensor"] else torch.zeros_like(p)
                st["t"] += 1
                st["m"].lerp_(p.grad, 1 - b1)
                square = p.grad.square().mean() if group["per_tensor"] else p.grad.square()
                st["v"].lerp_(square, 1 - b2)
                m = st["m"] / (1 - b1 ** st["t"])
                v = st["v"] / (1 - b2 ** st["t"])
                p.sub_(m / (v.sqrt() + group["eps"]), alpha=group["lr"])


def optimizer(name, params, lr):
    """The four optimizers of the project, and variants of Adam."""
    variants = {"adam_tensor": dict(per_tensor=True), "adam_b2_999": dict(betas=(0.9, 0.999))}
    if name in variants:
        return Adam(params, lr, **variants[name])
    return make_optimizer(name, params, lr, wd=0.0)


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])
