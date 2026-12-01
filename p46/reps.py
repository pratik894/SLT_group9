"""Extract hidden representations from every checkpoint of a run, for GULP / CCA / CKA / Procrustes.

For each checkpoint this stores the residual-stream representation at every layer
  emb      token + position embedding (input to block 1)
  block<i> output of block i
  final    output of the final LayerNorm (the features the unembedding reads; logits are
           linear in these, so this layer is the one most tied to the JS comparison)
on the same fixed set of n_tok token positions, sampled uniformly from n_seq held-out
sequences (same positions for every run, so representations are of the same inputs).

Outputs in the run folder:
  reps.npy        float16 [n_ckpt, n_layers, n_tok, d]
  reps_meta.json  steps, held-out loss per checkpoint (same batch as probe.py), layer names,
                  and the target token / frequency bucket / position of every sampled token
Run: python3 -m p46.reps --data DATA RUN_DIR [RUN_DIR ...]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .data import Data
from .probe import BUCKET_NAMES, DEVICE, LOSS_SEED, load_model, token_buckets

REP_SEED = 555


def layer_names(n_layer):
    return ["emb"] + [f"block{i + 1}" for i in range(n_layer)] + ["final"]


@torch.no_grad()
def hidden_states(model, x, bs=16):
    """List over layers of [B*T, d] float32 tensors."""
    outs = None
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        T = xb.shape[1]
        h = model.wte(xb) + model.wpe(torch.arange(T, device=xb.device))
        hs = [h]
        for blk in model.h:
            h = blk(h)
            hs.append(h)
        hs.append(model.ln_f(h))
        hs = [t.reshape(-1, t.shape[-1]).float() for t in hs]
        outs = [[t] for t in hs] if outs is None else [o + [t] for o, t in zip(outs, hs)]
    return [torch.cat(o) for o in outs]


@torch.no_grad()
def heldout_loss(model, x, y, bs=16):
    tot = 0.0
    for i in range(0, len(x), bs):
        tot += model.loss(x[i:i + bs], y[i:i + bs]).item() * len(x[i:i + bs])
    return tot / len(x)


def process_run(run_dir, data, n_seq=64, n_tok=4096, n_loss_seq=64, min_pos=1, every=1):
    with open(os.path.join(run_dir, "args.json")) as f:
        args = json.load(f)
    T = args["T"]
    x, y = data.fixed_batch("val", REP_SEED, n_seq, T)
    rng = np.random.default_rng(REP_SEED)
    cand = np.array([i for i in range(n_seq * T) if i % T >= min_pos])  # skip position 0 (no context)
    pos = np.sort(rng.choice(cand, min(n_tok, len(cand)), replace=False))
    targets = y.reshape(-1)[pos].numpy()
    buckets = token_buckets(data.counts)[targets]
    xl, yl = data.fixed_batch("val", LOSS_SEED, n_loss_seq, T)
    x, xl, yl = x.to(DEVICE), xl.to(DEVICE), yl.to(DEVICE)
    pos_t = torch.from_numpy(pos).to(DEVICE)
    ckpts = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))[::every]
    names = layer_names(args["n_layer"])
    out = np.lib.format.open_memmap(os.path.join(run_dir, "reps.npy.tmp"), mode="w+", dtype=np.float16,
                                    shape=(len(ckpts), len(names), len(pos), args["n_embd"]))
    steps, losses = [], []
    for c, path in enumerate(ckpts):
        model, ck = load_model(path, args, data.vocab_size)
        for l, h in enumerate(hidden_states(model, x)):
            out[c, l] = h[pos_t].cpu().numpy().astype(np.float16)
        steps.append(int(ck["step"]))
        losses.append(heldout_loss(model, xl, yl))
        print(f"{os.path.basename(run_dir)} step {steps[-1]} loss {losses[-1]:.4f}", flush=True)
    out.flush()
    del out
    os.replace(os.path.join(run_dir, "reps.npy.tmp"), os.path.join(run_dir, "reps.npy"))
    meta = {"steps": steps, "loss": losses, "layers": names, "positions": pos.tolist(),
            "targets": targets.tolist(), "buckets": buckets.tolist(), "bucket_names": BUCKET_NAMES,
            "context_pos": (pos % T).tolist(), "n_seq": n_seq, "T": T, "opt": args["opt"],
            "data_seed": args["data_seed"], "lr": args["lr"]}
    with open(os.path.join(run_dir, "reps_meta.json"), "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n_seq", type=int, default=64)
    ap.add_argument("--n_tok", type=int, default=4096, help="token positions per representation (n)")
    ap.add_argument("--every", type=int, default=1, help="use every k-th checkpoint")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    d = Data(a.data)
    for r in a.runs:
        process_run(r, d, n_seq=a.n_seq, n_tok=a.n_tok, every=a.every)
