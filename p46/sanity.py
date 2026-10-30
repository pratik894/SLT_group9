"""Week-1 sanity checks: D_AA = 0 (bit-identical rerun) and D_AA' small (different data order)."""
import argparse
import json
import os
import shutil

from .compare import js_top1, load_run
from .data import Data
from .probe import process_run
from .train import main as train


def run(data, out, seed, opt, lr, steps, extra):
    if os.path.exists(out):
        shutil.rmtree(out)
    train(["--data", data, "--out", out, "--opt", opt, "--lr", str(lr), "--steps", str(steps),
           "--data_seed", str(seed), "--n_ckpt", "4"] + extra)
    process_run(out, Data(data), do_sharp=False)
    return load_run(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/sanity")
    ap.add_argument("--opt", default="adamw")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=200)
    a, extra = ap.parse_known_args()
    r1 = run(a.data, f"{a.out}/a", 0, a.opt, a.lr, a.steps, extra)
    r2 = run(a.data, f"{a.out}/a_rerun", 0, a.opt, a.lr, a.steps, extra)
    r3 = run(a.data, f"{a.out}/a_seed1", 1, a.opt, a.lr, a.steps, extra)
    out = {"steps": r1["steps"],
           "D_AA (same seed rerun)": [js_top1(r1["logp"][i], r2["logp"][i])[0] for i in range(len(r1["steps"]))],
           "D_AA' (different data order)": [js_top1(r1["logp"][i], r3["logp"][i])[0] for i in range(len(r1["steps"]))],
           "loss": r1["loss"]}
    print(json.dumps(out, indent=1))
    with open(f"{a.out}/sanity.json", "w") as f:
        json.dump(out, f, indent=1)
