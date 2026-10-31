#!/usr/bin/env bash
# Reproduces the CPU-scale results in this folder (Tiny Shakespeare, ~1.1M-param model).
# About 2-3 hours on 4 CPU cores. Run from this folder.
set -e
mkdir -p data_raw runs/sweep runs/main
curl -sS -o data_raw/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python3 -m p46.data --out data/shakes --source text --raw data_raw/tinyshakespeare.txt --vocab 2048
M="--B 16 --T 128 --n_embd 128 --threads 1"
# Week 1: LR sweep (600 steps) and sanity checks
for c in "sgd 0.1" "sgd 0.3" "sgd 1" "sgd 3" "adamw 3e-4" "adamw 1e-3" "adamw 3e-3" "adamw 1e-2" \
         "lion 3e-5" "lion 1e-4" "lion 3e-4" "lion 1e-3" "lion 3e-3"; do
  set -- $c
  echo "python3 -m p46.train --data data/shakes --out runs/sweep/$1_$2 --opt $1 --lr $2 --steps 600 --warmup 30 --n_ckpt 6 $M"
done | xargs -P4 -I{} sh -c "{}"
python3 -m p46.sanity --data data/shakes --out runs/sanity --opt adamw --lr 3e-3 --steps 200 --warmup 20 $M
# Week 2: main grid, 3 optimizers x 3 data-order seeds, same init
for o in "sgd 0.3" "adamw 3e-3" "lion 1e-3"; do set -- $o; for s in 0 1 2; do
  echo "python3 -m p46.train --data data/shakes --out runs/main/$1_s$s --opt $1 --lr $2 --data_seed $s --steps 1500 --warmup 60 --n_ckpt 40 $M"
done; done | xargs -P4 -I{} sh -c "{}"
# Weeks 2-3: probe log-probs, held-out loss, sharpness on every checkpoint
ls -d runs/main/*_s? | xargs -P4 -I{} python3 -m p46.probe --data data/shakes --threads 1 --sharp_iters 40 {}
python3 -m p46.figures --runs runs/main --out figures
python3 -m p46.sweep_fig runs/sweep figures/F0b_lr_sweep.png
# Copy the small JSON outputs (not checkpoints or probe arrays) into results/
for r in runs/sweep/* runs/main/*_s?; do
  mkdir -p "results/${r#runs/}" && cp "$r"/*.json "results/${r#runs/}/"
done
cp runs/sanity/sanity.json results/sanity.json
