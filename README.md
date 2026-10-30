# STL_group9

## Project 46: When do optimizers learn different functions?

Anthony Wang and Pratik Bhandari, Group 09, 9.520/6.7910 Fall 2026.
Code and CPU-scale results for weeks 1 to 3 (up to the Oct 30 checkpoint).

## Layout
- `p46/data.py`: corpus prep, BPE tokenizer, seeded batch order (batch at step t = f(data_seed, t))
- `p46/model.py`: nanoGPT-style decoder (explicit attention so Hessian-vector products work)
- `p46/train.py`: one run; SGD+momentum / AdamW / Lion; log-spaced checkpoints with optimizer state; `--init_from/--start_step` for the week-4 switching experiment
- `p46/probe.py`: post-hoc per checkpoint: probe log-probs, held-out loss, per-frequency-bucket loss, sharpness lambda_max(H) and Adam-preconditioned lambda_max(P^-1/2 H P^-1/2)
- `p46/compare.py`: JS divergence and top-1 agreement at matched step / matched loss, noise floor, onset detection, prediction-space PCA
- `p46/figures.py`, `p46/sweep_fig.py`: figures F0, F1, F2, F3, F6 (+ top-1 variants, LR sweep)
- `p46/sanity.py`: D_AA = 0 and D_AA' checks
- `run_cpu_small.sh`: reproduces everything here (~2-3 h on 4 CPU cores)
- `run_gpu_full.sh`: the plan's full configuration (TinyStories, 4k BPE, d=256, ctx 256, 5k steps); not run yet
- `figures/`: all figures plus `analysis.json` (every curve) and `summary.json` (onsets, final losses)
- `results/`: per-run `eval.json`, `log.json`, `args.json`, the LR sweep logs, and `sanity.json`

The checkpoint report is `checkpoint.tex` / `checkpoint.pdf`. Checkpoints and probe log-prob arrays (~6 GB) are not included; rerun the scripts to regenerate them.

## Setup
`pip install torch numpy matplotlib tokenizers scipy` (plus `datasets` for TinyStories).
Run all modules from this folder, e.g. `python3 -m p46.train --help`.

## Which script makes what in the checkpoint report
| Report item | Produced by |
| --- | --- |
| LR sweep figure (Fig. 1a) | `p46/train.py` runs in `runs/sweep`, then `python3 -m p46.sweep_fig runs/sweep figures/F0b_lr_sweep.png` |
| Sanity checks (D_AA, D_AA') | `python3 -m p46.sanity` -> `runs/sanity/sanity.json` |
| F0 loss curves, F1, F1b, F2, F2b, F6, onset tables | `python3 -m p46.figures --runs runs/main --out figures` (uses `p46/compare.py`) |
| F3 sharpness + sharpness table | `python3 -m p46.probe` (sharpness per checkpoint), then `p46.figures` |
| JS / matched-loss tables | `figures/analysis.json` (all curves), `figures/summary.json` (onsets, final losses) |

`run_cpu_small.sh` runs the whole chain in order.
