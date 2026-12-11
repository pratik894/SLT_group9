# Stitching and linear-probe follow-up (Dec 9)
Question: do the equal-loss representation differences between SGD+momentum, AdamW and Lion matter, or are they a re-encoding?
Model: 0.82M-param char-level GPT on Tiny Shakespeare (4 layers, d=128, ctx 64, 3000 steps, CPU), shared init, 3 data orders per optimizer, matched at held-out loss 1.57.

- `P2_stitching.png`: stitching penalty after blocks 1-4 (least-squares and task-trained affine maps).
- `P1_probes.png`: linear-probe accuracy per block for 6 targets.
- `appendix_stitching.tex`: appendix section (now Appendix D of `joint_paper/paper.tex`).
- `results/final` (loss 1.57; probes, stitching, GULP/JS), `results/loss180` and `results/step3000` (probe + GULP robustness checks), `results/train_logs`.
- `code/`: common.py (model/data), train.py (`python train.py <opt> <seed>`), analyze.py (`python analyze.py <target_loss> <tag>`), figs.py.
Runtime: about 25 min training (4 CPU cores) + 37 min stitching.

Setup: put Tiny Shakespeare at `stitching_probes/data/input.txt` (or set `STITCH_ROOT` to a folder containing `data/input.txt`); checkpoints go to `runs/`, analysis output to `out/`.
