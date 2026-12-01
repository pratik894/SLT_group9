#!/usr/bin/env bash
# Is the run alive, and what is it doing?  Usage: bash ~/project46/status.sh
cd "$(dirname "$0")"
if pgrep -u "$(whoami)" -f "^bash run_gpu_gulp[.]sh" >/dev/null; then echo "RUNNING"; else echo "NOT RUNNING"; fi
pgrep -u "$(whoami)" -af "^[^ ]*python[0-9.]* -m p46[.]" | sed "s/^/  /" | cut -c1-150
free -h | head -2
command -v rocm-smi >/dev/null && rocm-smi --showuse --showmemuse 2>/dev/null | grep -E "GPU use|VRAM" | head -2
echo "--- run.log (last 15 lines) ---"; tail -15 run.log 2>/dev/null
L=$(ls -t logs/*.log logs/*/*.log 2>/dev/null | head -1); [[ -n $L ]] && { echo "--- $L ---"; tail -3 "$L"; }
