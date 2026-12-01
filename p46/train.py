"""Train one run: fixed init seed, seeded batch order, log-spaced checkpoints.

Also used for the switching experiment (F4): --init_from loads optimizer A's
checkpoint at step t and finishes training with a fresh optimizer B on the same
batch stream and the same global LR schedule.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .data import Data
from .model import GPT, GPTConfig


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): sign of an interpolated momentum."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p)
                m = st["exp_avg"]
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-group["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def orthogonalize(g, steps=5):
    """Approximate U V^T from the SVD g = U S V^T, by the quintic Newton-Schulz iteration
    of Jordan et al. (singular values end up in about [0.7, 1.2] rather than exactly 1)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(steps):
        xxt = x @ x.T
        x = a * x + (b * xxt + c * xxt @ xxt) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al., 2024): orthogonalized Nesterov momentum.

    Every parameter is viewed as a matrix [shape[0], rest]: conv filters are flattened and
    a bias is a single column, for which orthogonalizing amounts to normalizing."""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                m = st["momentum_buffer"]
                m.lerp_(p.grad, 1 - beta)
                update = orthogonalize(p.grad.lerp(m, beta).reshape(len(p), -1))
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                scale = max(1.0, update.shape[0] / update.shape[1]) ** 0.5
                p.add_(update.view_as(p), alpha=-group["lr"] * scale)


def make_optimizer(name, params, lr, wd):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "adam":  # the same optimizer as "adamw" when wd is 0
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if name == "muon":
        return Muon(params, lr=lr, momentum=0.95, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
    if name == "lion":
        return Lion(params, lr=lr, betas=(0.9, 0.99), weight_decay=wd)
    raise ValueError(name)


def lr_at(step, base_lr, warmup, total, min_frac=0.1):
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def ckpt_steps(total, n):
    """~n checkpoint steps in [0, total]: 2/3 log-spaced (dense early), 1/3 linear (so that
    late training is covered too), always including 0 and total."""
    s = np.round(np.geomspace(1, total + 1, 2 * n // 3) - 1).astype(int)
    s = np.concatenate([s, np.linspace(0, total, n // 3 + 1).astype(int)])
    return sorted(set(np.unique(s).tolist()) | {0, total})


def dense_steps(until):
    """Extra early checkpoints (every 1, 2, 4, 8, 16 steps up to 32, 64, 128, 256, 512), capped at
    `until`, so that matched-loss comparisons early in training do not compare different losses."""
    out, lo = set(), 0
    for hi, stride in ((32, 1), (64, 2), (128, 4), (256, 8), (512, 16)):
        out |= set(range(lo, min(hi, until) + 1, stride))
        lo = hi
        if hi >= until:
            break
    return out


def model_config(args, vocab):
    return GPTConfig(vocab_size=vocab, block_size=args.T, n_layer=args.n_layer,
                     n_head=args.n_head, n_embd=args.n_embd)


@torch.no_grad()
def heldout_loss(model, xv, yv, bs=16):
    model.eval()
    tot = 0.0
    for i in range(0, len(xv), bs):
        tot += model.loss(xv[i:i + bs], yv[i:i + bs]).item() * len(xv[i:i + bs])
    model.train()
    return tot / len(xv)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt", required=True, choices=["sgd", "adam", "adamw", "lion", "muon"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--init_seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--n_ckpt", type=int, default=60)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--init_from", default=None, help="checkpoint to start from (switching)")
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--only_final", action="store_true", help="save only the final checkpoint")
    ap.add_argument("--dense_early", type=int, default=0,
                    help="add dense checkpoints up to this step (no optimizer state except for AdamW)")
    ap.add_argument("--val_batches", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)

    os.makedirs(a.out, exist_ok=True)
    data = Data(a.data)
    cfg = model_config(a, data.vocab_size)
    torch.manual_seed(a.init_seed)
    model = GPT(cfg)
    if a.init_from:
        model.load_state_dict(torch.load(a.init_from, map_location="cpu")["model"])
    model.to(a.device)
    opt = make_optimizer(a.opt, model.parameters(), a.lr, a.wd)
    xv, yv = (t.to(a.device) for t in data.fixed_batch("val", 12345, a.val_batches, a.T))
    regular = {a.steps} if a.only_final else set(ckpt_steps(a.steps, a.n_ckpt))
    save_at = regular | (dense_steps(a.dense_early) if a.dense_early and not a.only_final else set())
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump({k: v for k, v in vars(a).items() if k != "device"} | {"n_params": model.num_params(), "ckpt_steps": sorted(save_at)}, f, indent=1)

    log = []
    t0 = time.time()
    for step in range(a.start_step, a.steps + 1):
        if step in save_at:
            vl = heldout_loss(model, xv, yv)
            log.append({"step": step, "val_loss": vl, "time": time.time() - t0})
            # dense extras keep optimizer state only for AdamW (needed for preconditioned sharpness)
            keep_opt = step in regular or a.opt == "adamw"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict() if keep_opt else {"state": {}},
                        "step": step,
                        "lr": lr_at(min(step, a.steps - 1), a.lr, a.warmup, a.steps)},
                       os.path.join(a.out, f"ckpt_{step:06d}.pt"))
            print(f"step {step} val {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step == a.steps:
            break
        lr = lr_at(step, a.lr, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = (t.to(a.device) for t in data.train_batch(a.data_seed, step, a.B, a.T))
        loss = model.loss(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if not math.isfinite(loss.item()):
            log.append({"step": step, "diverged": True})
            print("diverged", flush=True)
            break
        if step % 10 == 0:
            log.append({"step": step, "train_loss": loss.item(), "lr": lr})
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
