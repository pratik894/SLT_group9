#!/usr/bin/env bash
# The configuration in the project plan: TinyStories, 4k BPE, 4L/4H/d=256, ctx 256, batch 64, 5k steps.
# Needs Hugging Face access and a GPU-sized budget (on CPU this is days). Not run yet.
# train.py and probe.py use CUDA automatically when it is available.
set -e
python3 -m p46.data --out data/tinystories --source tinystories --vocab 4096
M="--B 64 --T 256 --n_embd 256 --n_layer 4 --n_head 4 --steps 5000 --warmup 200 --n_ckpt 60"
# LR sweep: rerun with --steps 1000 over a grid, then put the winners here
for o in "sgd 0.3" "adamw 3e-3" "lion 1e-3"; do set -- $o; for s in 0 1 2; do
  python3 -m p46.train --data data/tinystories --out runs_full/main/$1_s$s --opt $1 --lr $2 --data_seed $s $M
done; done
for r in runs_full/main/*_s?; do python3 -m p46.probe --data data/tinystories --sharp_iters 40 $r; done
python3 -m p46.figures --runs runs_full/main --out figures_full
