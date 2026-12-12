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
| `figures/` | CPU-scale figures F0-F3, F6 for the Oct 30 checkpoint, plus `analysis.json` / `summary.json`, the switching figures F4c (one per architecture), the basin figures F7 to F12 and the summary figures H1 to H5, S1, S2 and A1 (each also as `*_cropped.png` without title) |
| `figures_gulp_smoke/` | G1-G7 from the CPU smoke test of the GULP pipeline |
| `results_gpu_run1/figures_full/` | First full GPU run (sparse early checkpoints, so early matched-loss points are confounded) |
| `results_gpu_v2/figures_v2/` | **Final GPU run**: all F and G figures, `analysis.json`, `gulp_analysis.json`, `gulp_summary.json`, per-run logs |
| `results_gpu_v2/logs/` | Stage logs of the final run |
| `results/` | CPU-scale per-run `eval.json` / `log.json` / `args.json`, LR sweep, sanity checks, switching (`cnn_switch/`, `switch/`), basin and alternating-optimizer results |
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
- `switch.py`: the same experiment on the MLP, vision transformer and ResNet of `basin.py`
- `basin.py`, `basin_fig.py`: when training commits to a basin: LR regimes, warmup, optimizer pulses and kicks on a small CNN, MLP, vision transformer and ResNet (figures F7 to F12)
- `basin_highlights.py`, `cnn_switch_highlights.py`: one-finding-per-figure summaries of the basin (H1 to H5) and switching (S1, S2) results
- `alternate.py`, `alternate_table.py`: two optimizers taking turns, one step each, on the CNN, and its summary table A1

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

## Optimizer switching experiment
Does the final function depend more on the optimizer that finishes training or on the starting
point a different optimizer handed it? Everything is matched in loss: the start optimizer hands
over when the train loss first reaches a switch level, every finish optimizer stops when it first
reaches a common end loss, and the LR is constant after warmup. Destinations are compared by the
JS divergence of their test predictions and by the loss barrier on the line between their weights.
On CIFAR-10 with a small CNN (`p46/cnn_switch.py`) and with the MLP, vision transformer and ResNet
of the next section (`p46/switch.py`).

Two choices keep the optimizers on an equal footing. Every optimizer runs at half of the LR at
which it trains fastest (from the `lr` experiment below): at the fastest LR itself the test loss
at equal train loss is already raised for Adam and Muon on the CNN. And a finisher, which starts
with empty state, raises its LR linearly over its first 20 steps: Adam at full LR with empty
state takes full-size steps in every coordinate, which in the pulse experiment below throws a
run out of its basin (`explore/adam/`).

Results (S1, S2; per architecture F4c and `figures/*_switch_summary.json`):

- **The start optimizer fixes the basin early (S1).** Two runs that differ only in start optimizer
  end with a barrier between them (CNN 0.25, MLP 0.09, ViT 0.21, ResNet 0.84) wherever the switch
  happens after the first one. Two runs that differ only in finish optimizer end as close as two
  runs that differ only in data order (0.06, 0.01, 0.02, 0.26) once the switch comes late, and
  already at the first switch level they are closer than runs with different starters on every
  architecture. On the MLP and ViT the start optimizer has left little trace at the first switch
  level (train loss 1.9): the basin is fixed between 1.9 and 1.6.
- **The test predictions hardly depend on either.** The JS divergence between destinations is at
  most 0.02 above that between data orders, whichever optimizer differs.
- **The test loss depends on them only a little (S2).** Averaged over the other optimizer, the
  choice of starter or of finisher moves the test loss by under 0.02 on the ViT and ResNet, where
  the spread across data orders is 0.01. On the CNN Muon gives the lowest test loss (0.76 alone,
  against 0.78 to 0.81), as a finisher and, when it hands over late, as a starter. On the MLP
  finishing with Adam, or starting with Lion, costs about 0.02.

From 25 minutes (MLP) to about two and a half hours (ViT; ResNet with `--seeds 3`) on one GPU,
under 2 GB of VRAM:

    uv run python -m p46.cnn_switch                    # 5 seeds x 4 start x 4 finish optimizers x 4 switch losses
    uv run python -m p46.cnn_switch_fig                # figures/F4c_cnn_switch.png, figures/cnn_switch_summary.json
    uv run python -m p46.switch --arch mlp             # also vit, resnet -> runs/switch/mlp
    uv run python -m p46.cnn_switch_fig --runs runs/switch/mlp --name mlp
    uv run python -m p46.cnn_switch_highlights         # S1, S2 (reads results/cnn_switch, results/switch/*/runs.json)

## When does training commit to a basin?
Follow-ups to the switching experiment, on a CNN, an MLP, a tiny vision transformer and a small
ResNet (`p46/basin.py`; CIFAR-10, one shared initialization per architecture, every run stopped
at the same train loss, LR constant after a 160-step warmup). Two destinations count as the same
basin when the loss has no barrier on the straight line between their weights.

| Experiment | Question | Figure |
| --- | --- | --- |
| `lr` | Every optimizer over a grid of LRs, three data orders each: what decides the basin, the optimizer, its LR or the data order? | F7, F10 |
| `warmup` | Does a longer LR warmup take the decision away from the data order? | F11 |
| `pulse` | SGD all the way except for 25, 100 or 400 steps of another optimizer: until when does a temporary switch change the basin? | F8, F8b, F10 |
| `kick` | Is a late pulse harmless because it moves the weights less, or because the same move matters less? | F9 |
| `radius` | How large a kick does the basin tolerate at each step? | F12 |

Results (details and all numbers in `figures/basin_summary.json`):

- **The data order picks the basin once the LR is large enough (F7).** At low LR, runs of one
  optimizer that differ only in data order end in the same basin; the barrier between them grows
  with the LR. For SGD, Adam and Muon on the CNN, MLP and ViT it leaves zero within a factor of
  about two of the LR at which the optimizer trains fastest; for Lion, and for every optimizer on
  the ResNet, it does so well below that LR. Past the fastest LR, training gets slower, the average
  of the runs' weights stops working, and on the CNN and MLP the test loss at equal train loss
  rises sharply (not on the ViT and ResNet).
- **The LR matters more for the function than the optimizer does.** Different optimizers at low LR
  are closer in their test predictions (JS 0.04 to 0.06) than one optimizer is to itself at a high
  LR (0.06 to 0.15), on all four architectures. In weight space each optimizer still has its own
  basin at low LR.
- **A longer warmup removes the lottery (F11).** At each optimizer's fastest LR, the barrier between
  data orders falls from as much as 1.6 with no warmup to at most 0.08 with 2560 warmup steps.
- **A brief switch of optimizer changes the basin only early (F8).** A pulse in the first 50 to 100
  steps moves the run to a different basin; a few hundred steps later the same pulse leaves little
  or no trace. A 25-step pulse stops having any effect by step 400 at the latest, and a 100-step
  pulse by step 800, for every optimizer on every architecture. Adam's and Muon's pulses last
  longest: their effect is gone two to eight times later than that of SGD's. (A pulse raises its LR over its
  first 20 steps. Without that ramp Adam's pulses, and only Adam's, changed the basin far longer,
  on the ResNet at any time: see `explore/adam/`.)
- **Timing decides the basin, dose shifts the function (F8b).** The test predictions move little:
  the JS divergence between a pulsed and the unpulsed run is about 0.01 nats above that of the
  no-pulse control. This difference is ordered by the length of the pulse at every start step. A
  400-step pulse leaves it whenever it comes (0.01 to 0.03, early or late), while that of a 25- or
  100-step pulse fades for late pulses on the CNN, ViT and ResNet.
- **The window closes because the basin widens (F9, F12).** A late pulse still moves the weights
  half to three quarters as far as an early one. And the weight change caused by the pulse at
  step 0, added to the weights at a later step, changes the basin less and less: its barrier falls
  from 0.11 to 0.55 at step 0 to at most 0.05 at the last step tested. The largest kick that
  leaves the basin unchanged grows linearly with the distance the run has moved from the init,
  with a slope of 0.9 to 1.2 (CNN, MLP, ViT; not run on the ResNet).
- **One angle predicts it (F10).** Seen from the init, a pulsed run that ends within about 40
  degrees (CNN, ViT, ResNet) or 50 degrees (MLP) of the unpulsed run shares its basin, whatever
  the pulse optimizer, its length and its timing (rank correlation between barrier and cosine
  -0.86 to -0.94). Muon's pulses on the MLP follow a curve of their own.

Known before, and reproduced here: networks become stable to the data order early in training
(Frankle et al., 2020), and Adam breaks linear connectivity more than SGD unless its LR is lowered
or warmed up (Altintas et al., 2023).

For each architecture (`cnn`, `mlp`, `vit`, `resnet`; a few hours per architecture on one GPU):

    for e in lr warmup pulse kick radius; do uv run python -m p46.basin $e --arch cnn; done
    uv run python -m p46.basin_fig     # figures/F7 ... F12, figures/basin_summary.json

`warmup` reads the results of `lr`. `--init_seed 1` repeats an experiment from a second
initialization (`results/basin/*_init1.json`). The rough scripts of the exploration that led
here, and a few results that exist only there, are in `explore/basin/`.

## Alternating optimizers
Two optimizers take turns on the CNN, one step each, each at its own fastest learning rate
(`p46/alternate.py`; same model, data and stopping rule as the switching experiment, three data
orders, a run fails if it
has not reached train loss 0.5 after 20,000 steps). Two variants:

- **Stale states (default).** Each optimizer keeps its own momentum and second moments between its
  turns, so it continues from the state it had two steps earlier and never sees the gradients of
  the other's steps.
- **States that see every step (`--see_all`).** Every optimizer updates its state on every step and
  only the one whose turn it is moves the weights.

Results (`results/alternate/`, at 1x and 0.25x of every optimizer's learning rate). Steps to the
end loss / test loss there, mean over the runs that reached it (also as `figures/A1_alternating.png`):

| Schedule | Stale states, 1x LR | Stale states, 0.25x LR | States that see every step, 1x LR | States that see every step, 0.25x LR |
| --- | --- | --- | --- | --- |
| **One optimizer alone** | | | | |
| SGD+mom | 2,593 / 0.80 | 8,420 / 0.81 | 2,593 / 0.80 | 8,420 / 0.81 |
| Adam | 1,607 / 0.86 | 2,967 / 0.79 | 1,607 / 0.86 | 2,967 / 0.79 |
| Lion | 1,920 / 0.79 | 4,773 / 0.79 | 1,920 / 0.79 | 4,773 / 0.79 |
| Muon | 907 / 0.79 | 1,673 / 0.77 | 907 / 0.79 | 1,673 / 0.77 |
| **Taking turns with a copy of itself** | | | | |
| SGD+mom | 2,513 / 0.81 | 8,187 / 0.81 | 2,593 / 0.80 | 8,420 / 0.81 |
| Adam | 2,553 / 0.88 | 4,493 / 0.77 | 1,607 / 0.86 | 2,967 / 0.79 |
| Lion | never | never | 1,920 / 0.79 | 4,773 / 0.79 |
| Muon | 1,160 / 0.86 | 1,873 / 0.77 | 907 / 0.79 | 1,673 / 0.77 |
| **Two different optimizers taking turns** | | | | |
| SGD+mom and Adam | 16,980 / 1.35 (1 of 6 runs) | never | 1,727 / 0.82 | 4,100 / 0.79 |
| SGD+mom and Lion | never | never | 1,800 / 0.80 | 5,680 / 0.80 |
| SGD+mom and Muon | never | 3,307 / 0.76 | 1,023 / 0.76 | 2,480 / 0.74 |
| Adam and Lion | 5,143 / 0.95 | 5,947 / 0.81 | 1,393 / 0.80 | 3,503 / 0.79 |
| Adam and Muon | never | 2,510 / 0.74 | 1,037 / 0.78 | 2,037 / 0.74 |
| Lion and Muon | never | 14,710 / 0.86 | 987 / 0.75 | 2,307 / 0.74 |

- **With stale states most mixes fail.** SGD with Adam or with Lion does not reach the end loss at
  either learning rate. Mixes with Muon blow up or stall at 1x and train at 0.25x. Only Adam with
  Lion trains at both, taking two to three times the steps of Adam alone.
- **A stale copy of itself is already a handicap.** Two instances of one optimizer taking turns
  cost SGD nothing, Adam 50 to 60% more steps and Muon 10 to 30%, and stop Lion from reaching the
  end loss at all.
- **Consecutive updates oppose each other.** The cosine between one weight update and the next is
  +0.4 to +0.9 for an optimizer alone and -0.4 to -0.8 for an optimizer with a stale copy of
  itself: each instance only sees every other gradient, so a back-and-forth of period two looks
  to it like a steady push. (This reading fits the cosines but is not tested further, and does
  not explain why SGD and Adam fail together when each tolerates a stale copy of itself.)
- **With states that see every step all mixes train.** Self-alternation is then identical to the
  optimizer alone. A mix needs a number of steps between those of its parents or fewer than both,
  and in five of the six pairs the barrier from the mix to either parent is smaller than the
  barrier between the parents.
- **Not a clear gain in test loss.** Mixes with Muon reach a test loss of 0.75 to 0.79 against 0.79
  to 0.86 for the optimizers alone, but Muon alone at half its learning rate reaches 0.76, and in
  a mix Muon takes half the steps.

About 40 minutes per run on one GPU:

    uv run python -m p46.alternate                         # stale states -> results/alternate/cnn_lr1.json
    uv run python -m p46.alternate --see_all --lr_scale 0.25
    uv run python -m p46.alternate_table                   # figures/A1_alternating.png and the table above

## Which script makes what in the checkpoint report
| Report item | Produced by |
| --- | --- |
| LR sweep figure (Fig. 1a) | `p46/train.py` runs in `runs/sweep`, then `python3 -m p46.sweep_fig runs/sweep figures/F0b_lr_sweep.png` |
| Sanity checks (D_AA, D_AA') | `python3 -m p46.sanity` -> `runs/sanity/sanity.json` |
| F0 loss curves, F1, F1b, F2, F2b, F6, onset tables | `python3 -m p46.figures --runs runs/main --out figures` (uses `p46/compare.py`) |
| F3 sharpness + sharpness table | `python3 -m p46.probe` (sharpness per checkpoint), then `p46.figures` |
| JS / matched-loss tables | `figures/analysis.json` (all curves), `figures/summary.json` (onsets, final losses) |

`run_cpu_small.sh` runs the whole chain in order.
