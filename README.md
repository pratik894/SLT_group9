# SLT_group9

## Project 46: When do optimizers learn different functions?

Anthony Wang and Pratik Bhandari, Group 09, 9.520/6.7910 Fall 2026.

We train small nanoGPT-style language models with SGD + momentum, AdamW and Lion from the same
initialization and data order, and ask whether they end up computing different functions when they
reach the **same loss**. Two kinds of comparison are made at matched held-out loss, each against a
seed-noise floor (same optimizer, different data-order seed):

- **Predictions:** Jensen-Shannon divergence and top-1 agreement of next-token distributions (F-figures).
- **Representations:** GULP distance (Boix-Adsera et al., NeurIPS 2022), layer by layer, with CCA,
  linear CKA and Procrustes as baselines (G-figures).

**Main result (full TinyStories run, `results_gpu_v2/`):** at equal loss the three optimizers learn
clearly different representations, above the seed floor at every layer. SGD is the most different;
AdamW and Lion are closest to each other. Representations differ more than predictions do. The
hypotheses about a shared early path (H1) are only partly supported, and the sharpness-onset (H2),
rare-token (H3) and later-layers-first (H4) hypotheses are not supported.

## Repository layout

| Path | Contents |
| --- | --- |
| `p46/` | All code (see below) |
| `run_cpu_small.sh` | Weeks 1 to 3 pipeline at CPU scale (Tiny Shakespeare, ~1M params, ~2-3 h on 4 cores) |
| `run_gpu_full.sh` | The plan's original full JS configuration |
| `run_gpu_gulp.sh` | The full TinyStories experiment on a GPU, JS and GULP sides together (`SMOKE=1` runs a 3-minute CPU check) |
| `launch.sh`, `status.sh` | Start `run_gpu_gulp.sh` in the background on a server so it survives logout (log in `run.log`), and check on it |
| `figures/` | CPU-scale figures F0-F3, F6 for the Oct 30 checkpoint, plus `analysis.json` / `summary.json` and the CNN switching figure F4c |
| `figures_gulp_smoke/` | G1-G7 from the CPU smoke test of the GULP pipeline |
| `results_gpu_run1/figures_full/` | First full GPU run (sparse early checkpoints, so early matched-loss points are confounded) |
| `results_gpu_v2/figures_v2/` | **Final GPU run**: all F and G figures, `analysis.json`, `gulp_analysis.json`, `gulp_summary.json`, per-run logs |
| `results_gpu_v2/logs/` | Stage logs of the final run |
| `results/` | CPU-scale per-run `eval.json` / `log.json` / `args.json`, LR sweep, sanity checks, CNN switching results |
| `checkpoint.tex/.pdf` | Oct 30 checkpoint report |
| `figures_assumptions/` | Figures and assumptions write-up (Nov 12) |
| `slides/` | Final presentation (Beamer), presenter guide, talk script and Q&A cheat sheet, with their figures |

Checkpoints, model weights and probe log-prob arrays (several GB) are not included; rerun the
scripts to regenerate them.

### Code (`p46/`)
- `data.py`: corpus prep, BPE tokenizer, seeded batch order (batch at step t = f(data_seed, t)); TinyStories is streamed
- `model.py`: nanoGPT-style decoder (explicit attention so Hessian-vector products work)
- `train.py`: one run; SGD+momentum / AdamW / Lion / Muon; log-spaced (and optional dense early) checkpoints with optimizer state; `--init_from/--start_step` for switching
- `probe.py`: per checkpoint: probe log-probs, held-out loss, per-frequency-bucket loss, sharpness lambda_max(H) and Adam-preconditioned sharpness
- `compare.py`: JS divergence and top-1 agreement at matched step / matched loss (nearest checkpoint within 0.05 nats), noise floor, onsets, prediction-space PCA
- `figures.py`, `sweep_fig.py`: figures F0, F1, F2, F3, F6 (+ top-1 variants, LR sweep)
- `sanity.py`: D_AA = 0 and D_AA' checks
- `gulp.py`: GULP distance plus CCA, linear CKA and Procrustes; `test_gulp.py` checks it against the paper
- `reps.py`: hidden representations of every checkpoint at every layer on fixed held-out token positions
- `compare_reps.py`: GULP / CCA / CKA / Procrustes per layer at matched step and matched loss, seed floor, onsets, frequency buckets, MDS embedding
- `figures_gulp.py`: figures G1-G7 and `gulp_summary.json`
- `pick_lr.py`: best LR per optimizer from a sweep folder
- `cnn_switch.py`, `cnn_switch_fig.py`: optimizer-switching experiment on a small CIFAR-10 CNN and its figure F4c

## Setup
`uv sync` (add `--extra tinystories` for TinyStories), then run all modules from the repo root,
e.g. `uv run python -m p46.train --help`. Without uv:
`pip install torch numpy matplotlib tokenizers scipy datasets`.

On an AMD GPU, install the ROCm builds of torch instead: `uv sync --no-default-groups --group rocm`,
and pass the same two flags to `uv run` (or call `.venv/bin/python` directly).

## Running the full experiment on a GPU server
Copy the repo to the server (for example to `~/project46`), then:

    bash ~/project46/launch.sh     # starts run_gpu_gulp.sh in the background
    bash ~/project46/status.sh     # is it running, and what stage is it on

Settings are passed as environment variables (for example `STAGES="gulp figs" bash launch.sh`); see
the top of `run_gpu_gulp.sh`. The final run peaked at about 58 GB of RAM.

## Figures
| Figure | What it shows |
| --- | --- |
| F0 / F0b | Loss curves (3 data-order seeds) / LR sweep |
| F1 / F1b | JS divergence / top-1 agreement between optimizers vs step |
| F2 / F2b | The same at matched loss, against the seed floor |
| F3 | Sharpness vs stability thresholds (2/eta for GD; 3.8/eta for SGD with momentum 0.9), onset steps marked |
| F6 | Prediction-space PCA of all checkpoints |
| G1 / G2 | GULP between optimizers vs step / at matched loss, one panel per layer, against the seed floor |
| G3 | Layer x matched-loss heat map of (D_AB - floor) / floor sd |
| G4 | D_AB / floor at the final matched loss for every lambda and for CCA, CKA, Procrustes |
| G5 | All representation metrics along training at the last layer |
| G6 | MDS embedding of all checkpoints by GULP distance |
| G7 | Gap restricted to rare vs common target tokens (H3) |

## CNN switching experiment
Does the final function depend more on the optimizer that finishes training or on the starting
point a different optimizer handed it? Everything is matched in loss: the start optimizer hands
over when the train loss first reaches a switch level, every finish optimizer stops when it first
reaches a common end loss, and the LR is constant after warmup. Destinations are compared by the
JS divergence of their test predictions and by the loss barrier on the line between their weights.
About 30 minutes on one GPU, under 2 GB of VRAM:

    uv run python -m p46.cnn_switch --sweep   # LR sweep -> results/cnn_switch/lr_sweep.txt
    uv run python -m p46.cnn_switch           # 5 seeds x 4 start x 4 finish optimizers x 4 switch losses
    uv run python -m p46.cnn_switch_fig       # figures/F4c_cnn_switch.png, figures/cnn_switch_summary.json

## Which script makes what in the checkpoint report
| Report item | Produced by |
| --- | --- |
| LR sweep figure (Fig. 1a) | `p46/train.py` runs in `runs/sweep`, then `python3 -m p46.sweep_fig runs/sweep figures/F0b_lr_sweep.png` |
| Sanity checks (D_AA, D_AA') | `python3 -m p46.sanity` -> `runs/sanity/sanity.json` |
| F0 loss curves, F1, F1b, F2, F2b, F6, onset tables | `python3 -m p46.figures --runs runs/main --out figures` (uses `p46/compare.py`) |
| F3 sharpness + sharpness table | `python3 -m p46.probe` (sharpness per checkpoint), then `p46.figures` |
| JS / matched-loss tables | `figures/analysis.json` (all curves), `figures/summary.json` (onsets, final losses) |

`run_cpu_small.sh` runs the whole chain in order.
