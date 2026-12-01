"""Post-hoc evaluation of saved checkpoints.

For every checkpoint of a run this stores
  * log p(. | c) on the fixed probe set Q (float16, shape [n_ckpt, N, V]),
  * held-out loss and per-frequency-bucket held-out loss on a larger val batch,
  * sharpness lambda_max(H) and, for Adam, lambda_max(P^-1/2 H P^-1/2), on a fixed train batch.
Everything is computed from checkpoints, so training never has to be repeated.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import Data
from .model import GPT, GPTConfig

PROBE_SEED, LOSS_SEED, SHARP_SEED = 777, 4242, 999
# token-frequency buckets: relative frequency of the *target* token in train data
BUCKET_EDGES = [1e-2, 1e-3, 1e-4]  # >1e-2 | 1e-3..1e-2 | 1e-4..1e-3 | <1e-4
BUCKET_NAMES = ["freq > 1e-2", "1e-3 to 1e-2", "1e-4 to 1e-3", "< 1e-4"]


def token_buckets(counts):
    f = counts / counts.sum()
    b = np.full(len(f), len(BUCKET_EDGES), dtype=np.int64)
    for i, e in reversed(list(enumerate(BUCKET_EDGES))):
        b[f > e] = i
    return b


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path, args, vocab):
    cfg = GPTConfig(vocab_size=vocab, block_size=args["T"], n_layer=args["n_layer"],
                    n_head=args["n_head"], n_embd=args["n_embd"])
    m = GPT(cfg)
    ck = torch.load(path, map_location="cpu")
    m.load_state_dict(ck["model"])
    m.to(DEVICE)
    m.eval()
    return m, ck


@torch.no_grad()
def logprobs(model, x, bs=8):
    out = []
    for i in range(0, len(x), bs):
        out.append(F.log_softmax(model(x[i:i + bs]).float(), -1))
    return torch.cat(out).reshape(-1, out[0].shape[-1])


def _params(model):
    return [p for p in model.parameters() if p.requires_grad]


def hvp_fn(model, x, y):
    params = _params(model)
    loss = model.loss(x, y)
    grads = torch.autograd.grad(loss, params, create_graph=True)

    def hvp(vs):
        return torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
    return hvp, params


def power_iteration(op, shapes, iters=20, seed=0, tol=1e-4):
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(s, generator=g).to(DEVICE) for s in shapes]
    nrm = torch.sqrt(sum((t * t).sum() for t in v))
    v = [t / nrm for t in v]
    lam = 0.0
    for _ in range(iters):
        hv = op(v)
        new = sum((a * b).sum() for a, b in zip(v, hv)).item()
        nrm = torch.sqrt(sum((t * t).sum() for t in hv))
        v = [t / nrm for t in hv]
        if abs(new - lam) < tol * abs(new):
            lam = new
            break
        lam = new
    return lam


def lanczos_top(op, shapes, tol=1e-3, maxiter=300):
    """Largest algebraic eigenvalue by Lanczos (scipy eigsh, which='LA')."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    sizes = [int(np.prod(s)) for s in shapes]
    n = sum(sizes)

    def mv(x):
        x = torch.from_numpy(np.asarray(x, dtype=np.float32).ravel()).to(DEVICE)
        vs, i = [], 0
        for s, k in zip(shapes, sizes):
            vs.append(x[i:i + k].view(s))
            i += k
        return torch.cat([h.reshape(-1) for h in op(vs)]).double().cpu().numpy()

    vals = eigsh(LinearOperator((n, n), matvec=mv, dtype=np.float64), k=1, which="LA",
                 tol=tol, maxiter=maxiter, return_eigenvectors=False)
    return float(vals[0])


def top_eigenvalue(op, shapes, iters):
    """Largest *algebraic* eigenvalue. Plain power iteration finds the largest |lambda|, which
    can be a negative-curvature direction; in that case fall back to Lanczos (shifted power
    iteration converges far too slowly when |lambda_min| >> lambda_max)."""
    lam = power_iteration(op, shapes, iters)
    if lam >= 0:
        return lam
    return lanczos_top(op, shapes)


def sharpness(model, ck, opt_name, x, y, iters=20):
    model.train()
    hvp, params = hvp_fn(model, x, y)
    shapes = [p.shape for p in params]
    lam = top_eigenvalue(lambda v: [h.detach() for h in hvp(v)], shapes, iters)
    pre = None
    if opt_name == "adamw" and ck["opt"]["state"]:
        st = ck["opt"]["state"]
        b2 = ck["opt"]["param_groups"][0]["betas"][1]
        eps = ck["opt"]["param_groups"][0]["eps"]
        # P = diag(sqrt(v_hat) + eps), the Adam preconditioner (Cohen et al., 2022)
        dinv = []
        for i, p in enumerate(params):
            s = st[i]
            t = float(s["step"])
            vhat = s["exp_avg_sq"].to(DEVICE) / (1 - b2 ** t)
            dinv.append(1.0 / torch.sqrt(vhat.sqrt() + eps))

        def op(v):
            hv = hvp([d * t for d, t in zip(dinv, v)])
            return [d * h.detach() for d, h in zip(dinv, hv)]
        pre = top_eigenvalue(op, shapes, iters)
    model.eval()
    return lam, pre


def resharpen(run_dir, data, sharp_seqs=16, sharp_iters=20):
    """Recompute only the sharpness entries of an existing eval.json."""
    with open(os.path.join(run_dir, "args.json")) as f:
        args = json.load(f)
    with open(os.path.join(run_dir, "eval.json")) as f:
        res = json.load(f)
    xs, ys = (t.to(DEVICE) for t in data.fixed_batch("train", SHARP_SEED, sharp_seqs, args["T"]))
    res["sharp"], res["pre_sharp"] = [], []
    for path in sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt"))):
        model, ck = load_model(path, args, data.vocab_size)
        lam, pre = sharpness(model, ck, args["opt"], xs, ys, sharp_iters)
        res["sharp"].append(lam)
        res["pre_sharp"].append(np.nan if pre is None else pre)
        print(f"{os.path.basename(run_dir)} step {ck['step']} sharp {lam:.2f} pre {res['pre_sharp'][-1]:.1f}", flush=True)
    with open(os.path.join(run_dir, "eval.json"), "w") as f:
        json.dump(res, f)


def process_run(run_dir, data, n_probe_seq=16, n_loss_seq=64, sharp_seqs=16, do_sharp=True,
                sharp_iters=20, only_last=False):
    with open(os.path.join(run_dir, "args.json")) as f:
        args = json.load(f)
    T, V = args["T"], data.vocab_size
    xp, yp = data.fixed_batch("val", PROBE_SEED, n_probe_seq, T)
    xl, yl = data.fixed_batch("val", LOSS_SEED, n_loss_seq, T)
    xs, ys = data.fixed_batch("train", SHARP_SEED, sharp_seqs, T)
    xp, xl, yl, xs, ys = (t.to(DEVICE) for t in (xp, xl, yl, xs, ys))
    buckets = torch.from_numpy(token_buckets(data.counts)).to(DEVICE)
    yb = buckets[yl.reshape(-1)]
    ckpts = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))
    if only_last:
        ckpts = ckpts[-1:]
    steps, losses, blosses, sh, psh, lrs = [], [], [], [], [], []
    # written straight to disk (a full-size run is ~2 GB per run), not collected in memory
    tmp = os.path.join(run_dir, "probe_logp.npy.tmp")
    lps = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ckpts), xp.numel(), V))
    for c, path in enumerate(ckpts):
        model, ck = load_model(path, args, V)
        steps.append(ck["step"])
        lrs.append(ck["lr"])
        lps[c] = logprobs(model, xp).half().cpu().numpy()
        lp = logprobs(model, xl)
        nll = -lp.gather(1, yl.reshape(-1, 1)).squeeze(1)
        losses.append(nll.mean().item())
        blosses.append([nll[yb == b].mean().item() if (yb == b).any() else np.nan
                        for b in range(len(BUCKET_NAMES))])
        if do_sharp:
            lam, pre = sharpness(model, ck, args["opt"], xs, ys, sharp_iters)
            sh.append(lam)
            psh.append(np.nan if pre is None else pre)
        print(f"{os.path.basename(run_dir)} step {ck['step']} loss {losses[-1]:.4f}"
              + (f" sharp {sh[-1]:.1f} pre {psh[-1]:.1f}" if do_sharp else ""), flush=True)
    lps.flush()
    del lps
    os.replace(tmp, os.path.join(run_dir, "probe_logp.npy"))
    res = {"steps": steps, "loss": losses, "bucket_loss": blosses, "lr": lrs,
           "sharp": sh, "pre_sharp": psh, "probe_targets": yp.reshape(-1).tolist()}
    with open(os.path.join(run_dir, "eval.json"), "w") as f:
        json.dump(res, f)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--no_sharp", action="store_true")
    ap.add_argument("--only_last", action="store_true")
    ap.add_argument("--sharp_only", action="store_true", help="recompute sharpness in eval.json only")
    ap.add_argument("--sharp_iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    d = Data(a.data)
    for r in a.runs:
        if a.sharp_only:
            resharpen(r, d, sharp_iters=a.sharp_iters)
            continue
        process_run(r, d, do_sharp=not a.no_sharp, sharp_iters=a.sharp_iters, only_last=a.only_last)
