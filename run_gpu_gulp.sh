#!/usr/bin/env bash
# Full Project 46 experiment on a GPU server, with the GULP representation comparison.
#   TinyStories, 4k BPE, 4L/4H/d=256, ctx 256, batch 64, 5k steps; SGD+momentum, AdamW, Lion;
#   3 data-order seeds each, same init. Then:
#     outputs:          JS divergence / top-1 at matched loss + sharpness   (p46.probe, p46.figures -> F0-F6)
#     representations:  GULP (6 lambdas), CCA, CKA, Procrustes per layer (p46.reps, p46.compare_reps,
#                       p46.figures_gulp -> G1-G7)
#
# Usage, from this folder on the server (inside tmux so it survives logging out):
#   bash run_gpu_gulp.sh                         # all stages
#   STAGES="reps gulp figs" bash run_gpu_gulp.sh # re-run only some stages (each stage skips finished runs)
# Settings (environment variables):
#   GPU=0        which GPU to use (check nvidia-smi / rocm-smi for a free one); NVIDIA and AMD (ROCm) both work
#   ROCM_INDEX   force a PyTorch ROCm wheel index, e.g. ROCM_INDEX=rocm6.4 (default: newest that installs)
#   PAR=3        training / probing processes run at once on that GPU
#   SKIP_JS=1    skip probe log-probs + sharpness (the JS/H2 side); saves ~20 GB of disk and some time
#   N_TOK=4096   token positions per representation (n in the GULP paper; keep n >> d=256)
#   SMOKE=1      tiny CPU test on Tiny Shakespeare (a few minutes), to check the pipeline end to end
# Disk: ~30 GB checkpoints (with optimizer state) + ~18 GB probe log-probs + ~7 GB representations.
set -euo pipefail
cd "$(dirname "$0")"
STAGES=${STAGES:-"setup data sweep train probe reps gulp figs"}
GPU=${GPU:-0}; PAR=${PAR:-3}; SKIP_JS=${SKIP_JS:-0}; N_TOK=${N_TOK:-4096}; SMOKE=${SMOKE:-0}
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1  # ROCm honors CUDA_VISIBLE_DEVICES too
has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date '+%F %T')] $*"; }

if [[ $SMOKE == 1 ]]; then
  OUT=${OUT:-runs_smoke}; FIG=${FIG:-figures_smoke}; DATA=data/shakes_small; SWEEP_DIR=${SWEEP_DIR:-$OUT/sweep}
  M="--B 16 --T 64 --n_embd 64 --n_layer 2 --n_head 2 --steps 200 --warmup 20 --n_ckpt 12 --threads 1"; DENSE="--dense_early 16"; NEED_GB=1
  SWEEP_STEPS=60; REPS_ARGS="--n_seq 32 --n_tok 1024 --threads 1"; PROBE_ARGS="--threads 1 --sharp_iters 5"
else
  # v2 (Nov 28): dense early checkpoints + tolerance matching; the LR sweep from the first run is reused
  OUT=${OUT:-runs_v2}; FIG=${FIG:-figures_v2}; DATA=data/tinystories; SWEEP_DIR=${SWEEP_DIR:-runs_full/sweep}
  M="--B 64 --T 256 --n_embd 256 --n_layer 4 --n_head 4 --steps 5000 --warmup 200 --n_ckpt 60"; DENSE="--dense_early 512"; NEED_GB=100
  SWEEP_STEPS=1000; REPS_ARGS="--n_seq 64 --n_tok $N_TOK"; PROBE_ARGS="--sharp_iters 40"
fi
LOGS=logs/$(basename $OUT)
mkdir -p "$LOGS" "$SWEEP_DIR" "$OUT/main" "$FIG"
FREE_GB=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
log "free disk here: ${FREE_GB} GB (this run needs about ${NEED_GB} GB)"
if (( FREE_GB < NEED_GB )) && [[ ${FORCE_DISK:-0} != 1 ]] && has train; then
  echo "ERROR: not enough free disk. Free some space (old checkpoints are in runs_full/main/*/ckpt_*.pt)"
  echo "       or run again with FORCE_DISK=1 to try anyway."
  exit 1
fi
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python

if has setup; then
  log "setup: python venv + packages"
  [[ -d .venv ]] || python3 -m venv .venv
  PY=.venv/bin/python
  $PY -m pip install -q --upgrade pip
  $PY -m pip install -q numpy scipy matplotlib tokenizers datasets
  # PyTorch build that matches the GPU: NVIDIA -> default (CUDA) wheel; AMD -> ROCm wheel (torch.cuda works on ROCm too)
  VENDOR=cpu
  if command -v nvidia-smi >/dev/null 2>&1; then VENDOR=nvidia
  elif [[ -e /dev/kfd ]] || command -v rocm-smi >/dev/null 2>&1; then VENDOR=amd; fi
  log "GPU vendor: $VENDOR"
  if [[ $VENDOR == amd ]]; then
    if [[ ! -r /dev/kfd || ! -w /dev/kfd ]] || ! ls /dev/dri/renderD* >/dev/null 2>&1 || [[ ! -r $(ls /dev/dri/renderD* | head -1) ]]; then
      echo
      echo "ERROR: user '$(whoami)' cannot open the AMD GPU (/dev/kfd, /dev/dri/renderD*)."
      echo "  Groups now: $(id -nG)"
      echo "  Ask the server admin to run:   sudo usermod -aG render,video $(whoami)"
      echo "  then log out and back in (and start a new tmux session), and run this script again."
      exit 1
    fi
    if ! $PY -c "import torch, sys; sys.exit(0 if torch.version.hip else 1)" 2>/dev/null; then
      log "installing the ROCm build of PyTorch (replacing any CUDA build)"
      $PY -m pip uninstall -q -y torch torchvision torchaudio triton pytorch-triton-rocm 2>/dev/null || true
      $PY -m pip freeze | grep -E '^nvidia-' | cut -d= -f1 | xargs -r $PY -m pip uninstall -q -y || true
      ok=0
      for v in ${ROCM_INDEX:-rocm7.2 rocm7.1 rocm7.0 rocm6.4 rocm6.3 rocm6.2}; do
        log "  trying https://download.pytorch.org/whl/$v"
        if $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/$v; then ok=1; break; fi
      done
      [[ $ok == 1 ]] || { echo "ERROR: could not install a ROCm PyTorch wheel"; exit 1; }
    fi
  elif [[ $VENDOR == nvidia ]] || ! $PY -c "import torch" 2>/dev/null; then
    $PY -m pip install -q torch
  fi
  $PY -m p46.test_gulp
  $PY -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
  if [[ $SMOKE != 1 ]]; then
    $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'No GPU visible to PyTorch: check nvidia-smi / rocm-smi and GPU=')"
    # quick GPU check of the ops the pipeline uses (matmul, double backward, eigh)
    $PY - <<'PYEOF'
import torch
x = torch.randn(512, 64, device="cuda", requires_grad=True)
g, = torch.autograd.grad((x.tanh() ** 2).sum(), x, create_graph=True)
hv, = torch.autograd.grad(g.sum(), x)
S = (x.detach().T @ x.detach()).double()
torch.linalg.eigh(S.cpu())
print("GPU self-check ok:", torch.cuda.get_device_name(0))
PYEOF
  fi
fi

if has data && [[ ! -f $DATA/meta.json ]]; then
  log "data -> $DATA"
  if [[ $SMOKE == 1 ]]; then
    mkdir -p data_raw
    [[ -f data_raw/tinyshakespeare.txt ]] || curl -sS -o data_raw/tinyshakespeare.txt \
      https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
    $PY -m p46.data --out $DATA --source text --raw data_raw/tinyshakespeare.txt --vocab 1024
  else
    $PY -m p46.data --out $DATA --source tinystories --vocab 4096 2>&1 | tee $LOGS/data.log
  fi
fi

# Week-1 style LR sweep at full scale (short runs, final checkpoint only); the best LR per optimizer is used below.
if has sweep; then
  log "LR sweep ($SWEEP_STEPS steps)"
  for c in "sgd 0.03" "sgd 0.1" "sgd 0.3" "sgd 1" "sgd 3" "adamw 3e-4" "adamw 1e-3" "adamw 3e-3" "adamw 1e-2" "adamw 3e-2" \
           "lion 3e-5" "lion 1e-4" "lion 3e-4" "lion 1e-3" "lion 3e-3"; do
    set -- $c; d=$SWEEP_DIR/$1_$2
    [[ -f $d/log.json ]] || echo "$PY -m p46.train --data $DATA --out $d --opt $1 --lr $2 $M --steps $SWEEP_STEPS --only_final > $LOGS/sweep_$1_$2.log 2>&1"
  done | xargs -r -P "$PAR" -I{} sh -c "{}"
  $PY -m p46.sweep_fig $SWEEP_DIR $FIG/F0b_lr_sweep.png || true
fi
LRS=$($PY -m p46.pick_lr $SWEEP_DIR 2> >(tee -a $LOGS/lr_pick.log >&2) || true)
[[ -n $LRS ]] || LRS=$'sgd 0.3\nadamw 3e-3\nlion 1e-3'
log "learning rates: $(echo $LRS)"

if has train; then
  log "main grid: 3 optimizers x 3 seeds"
  while read -r o lr; do for s in 0 1 2; do d=$OUT/main/${o}_s$s
    [[ -f $d/log.json ]] || echo "$PY -m p46.train --data $DATA --out $d --opt $o --lr $lr --data_seed $s $M $DENSE > $LOGS/train_${o}_s$s.log 2>&1"
  done; done <<< "$LRS" | xargs -r -P "$PAR" -I{} sh -c "{}"
fi

if has probe && [[ $SKIP_JS != 1 ]]; then
  log "probe: log-probs, held-out loss, sharpness"
  for d in $OUT/main/*_s?; do [[ -f $d/eval.json ]] || echo "$PY -m p46.probe --data $DATA $PROBE_ARGS $d > $LOGS/probe_$(basename $d).log 2>&1"; done \
    | xargs -r -P "$PAR" -I{} sh -c "{}"
fi

if has reps; then
  log "reps: hidden representations per checkpoint and layer"
  for d in $OUT/main/*_s?; do [[ -f $d/reps.npy ]] || echo "$PY -m p46.reps --data $DATA $REPS_ARGS $d > $LOGS/reps_$(basename $d).log 2>&1"; done \
    | xargs -r -P "$PAR" -I{} sh -c "{}"
fi

if has gulp; then
  log "GULP / CCA / CKA / Procrustes analysis"
  $PY -m p46.compare_reps --runs $OUT/main --out $FIG --emb_every 6 2>&1 | tee $LOGS/compare_reps.log
fi

if has figs; then
  log "figures"
  $PY -m p46.figures_gulp --analysis $FIG/gulp_analysis.json --out $FIG
  if [[ $SKIP_JS != 1 ]]; then $PY -m p46.figures --runs $OUT/main --out $FIG; fi
  mkdir -p $FIG/run_logs
  for d in $OUT/main/*_s?; do mkdir -p $FIG/run_logs/$(basename $d); cp $d/*.json $FIG/run_logs/$(basename $d)/; done
  tar czf results_$(basename $FIG).tgz $FIG $LOGS
  log "done. Copy back with: scp <user>@<server>:$(pwd)/results_$(basename $FIG).tgz ."
fi
