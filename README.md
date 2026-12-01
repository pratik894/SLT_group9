# Project 46: When do optimizers learn different functions?

Code and CPU-scale results for weeks 1 to 3 (up to the Oct 30 checkpoint).

## Layout
- `p46/data.py`: corpus prep, BPE tokenizer, seeded batch order (batch at step t = f(data_seed, t))
- `p46/model.py`: nanoGPT-style decoder (explicit attention so Hessian-vector products work)
- `p46/train.py`: one run; SGD+momentum / AdamW / Lion; log-spaced checkpoints with optimizer state; `--init_from/--start_step` for the week-4 switching experiment
- `p46/probe.py`: post-hoc per checkpoint: probe log-probs, held-out loss, per-frequency-bucket loss, sharpness lambda_max(H) and Adam-preconditioned lambda_max(P^-1/2 H P^-1/2)
- `p46/compare.py`: JS divergence and top-1 agreement at matched step / matched loss, noise floor, onset detection, prediction-space PCA
- `p46/figures.py`, `p46/sweep_fig.py`: figures F0, F1, F2, F3, F6 (+ top-1 variants, LR sweep)
- `p46/sanity.py`: D_AA = 0 and D_AA' checks
- `p46/gulp.py`: GULP distance (Boix-Adsera et al., NeurIPS 2022) plus CCA, linear CKA and Procrustes baselines
- `p46/test_gulp.py`: checks GULP against the paper (Prop. 1 = Lemma 1, orthogonal invariance, triangle inequality, uniform bound on ridge-prediction gaps)
- `p46/reps.py`: hidden representations of every checkpoint at every layer (emb, each block, final LayerNorm) on a fixed set of held-out token positions
- `p46/compare_reps.py`: GULP / CCA / CKA / Procrustes per layer at matched step and matched loss, seed floor, onsets, frequency buckets, MDS embedding
- `p46/figures_gulp.py`: figures G1-G7 and `gulp_summary.json`
- `p46/pick_lr.py`: best LR per optimizer from a sweep folder
- `run_gpu_gulp.sh`: the full TinyStories experiment on a GPU server, JS and GULP sides together (see the top of the script; `SMOKE=1` runs a 3-minute CPU check)
- `run_cpu_small.sh`: reproduces everything here (~2-3 h on 4 CPU cores)
- `run_gpu_full.sh`: the plan's full configuration (TinyStories, 4k BPE, d=256, ctx 256, 5k steps); not run yet
- `figures/`: all figures plus `analysis.json` (every curve) and `summary.json` (onsets, final losses)
- `results/`: per-run `eval.json`, `log.json`, `args.json`, the LR sweep logs, and `sanity.json`

Checkpoints and probe log-prob arrays (~6 GB) are not included; rerun the scripts to regenerate them.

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

## GULP (representation) comparison
| Figure | What it shows |
| --- | --- |
| G1 / G2 | GULP (lambda = 0.01 by default) between optimizers vs step / at matched loss, one panel per layer, against the seed floor |
| G3 | layer x matched-loss heat map of (D_AB - floor) / floor sd: which layer separates first |
| G4 | D_AB / floor at the final matched loss for every lambda and for CCA, CKA, Procrustes |
| G5 | all metrics along training at the last layer |
| G6 | MDS embedding of all checkpoints by GULP distance |
| G7 | gap restricted to rare vs common target tokens (H3) |

On the server: `bash launch.sh` starts `run_gpu_gulp.sh` in the background so it survives logout (output in `run.log`); `bash status.sh` shows progress. Results come back as `results_figures_full.tgz`.
