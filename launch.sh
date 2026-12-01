#!/usr/bin/env bash
# (Re)start run_gpu_gulp.sh in the background so it keeps running after you log out.
# Output goes to run.log in this folder (the previous one is kept as run.log.prev).
# Usage on the server:  bash ~/project46/launch.sh      (pass settings as usual, e.g. STAGES="gulp figs")
# Check on it with:     bash ~/project46/status.sh
cd "$(dirname "$0")"
echo "== diagnostics =="
free -h
echo "Linger: $(loginctl show-user "$(whoami)" -p Linger --value 2>/dev/null || echo unknown)"
echo "KillUserProcesses: $(grep -hs '^KillUserProcesses' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf | tail -1 || true)"
echo "-- memory kills in the last 12 h (empty is good) --"
{ journalctl --since "-12h" --no-pager 2>/dev/null; journalctl --user --since "-12h" --no-pager 2>/dev/null; dmesg 2>/dev/null; } \
  | grep -iE "out of memory|oom-kill|killed process|systemd-oomd.*kill" | tail -10
tail -3 run.log 2>/dev/null | sed 's/^/last run.log: /'

echo "== stopping any old run =="
systemctl --user stop p46-gulp 2>/dev/null || true
tmux kill-session -t gulp 2>/dev/null || true
pkill -u "$(whoami)" -f "^bash run_gpu_gulp[.]sh" 2>/dev/null || true
pkill -u "$(whoami)" -f "^[^ ]*python[0-9.]* -m p46[.]" 2>/dev/null || true
sleep 2
[[ -f run.log ]] && mv run.log run.log.prev

echo "== starting =="
# Best: a systemd user service with lingering on (survives logout even if logind kills session processes).
[[ "$(loginctl show-user "$(whoami)" -p Linger --value 2>/dev/null)" == yes ]] || loginctl enable-linger "$(whoami)" 2>/dev/null || true
ENVKV=(); ENVARGS=()
for v in GPU PAR SKIP_JS N_TOK STAGES ROCM_INDEX SMOKE; do
  if [[ -n ${!v:-} ]]; then ENVKV+=("$v=${!v}"); ENVARGS+=(--setenv="$v=${!v}"); fi
done
if [[ "$(loginctl show-user "$(whoami)" -p Linger --value 2>/dev/null)" == yes ]] && \
   systemd-run --user --quiet --collect --unit=p46-gulp --working-directory="$PWD" "${ENVARGS[@]}" \
     bash -c 'exec bash run_gpu_gulp.sh > run.log 2>&1' 2>/dev/null; then
  echo "started as systemd user service p46-gulp (lingering on)"
else
  # Fallback: detached from this login (fine unless the server kills all processes at logout)
  env "${ENVKV[@]}" setsid nohup bash run_gpu_gulp.sh > run.log 2>&1 < /dev/null &
  disown || true
  echo "started detached with setsid/nohup (pid $!)"
  echo "NOTE: lingering is off, so if the run still stops at logout ask the admin: sudo loginctl enable-linger $(whoami)"
fi
sleep 5
tail -5 run.log
