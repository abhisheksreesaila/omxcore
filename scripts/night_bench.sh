#!/usr/bin/env bash
# Quiet-night scoreboard, 2026-11-12 (until 06:00 PST), on Linux or macOS. Stages run in priority order, each with its own report, so a run cut
# off at the deadline still leaves the earlier stages complete. A cut stage keeps its per-run log in the same folder.
set -u
cd "$(dirname "$0")/.."
PIXI="${PIXI:-$HOME/.pixi/bin/pixi}"
OUT="${OUT:-docs/bench/2026-11-12-night}"
DEADLINE=$(date -d "${DEADLINE:-06:00}" +%s)
mkdir -p "$OUT"
load1() { if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg; else sysctl -n vm.loadavg | awk '{print $2}'; fi; }  # Linux, macOS
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/driver.log"; }

# Wait up to 30 minutes for a quiet machine (1-minute load under 2); run anyway after that and say so.
for _ in $(seq 60); do
  load=$(load1)
  awk "BEGIN{exit !($load < ${QUIET:-2})}" && break
  log "waiting for quiet: load $load"; sleep 30
done
log "start: load $(load1), main $(git rev-parse --short HEAD)"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/driver.log"

stage() {  # name, then gate_scoreboard args
  local name=$1; shift
  local left=$(( DEADLINE - $(date +%s) ))
  if (( left < 300 )); then log "skip $name: deadline"; return; fi
  log "stage $name ($left s left): $*"
  timeout --signal=INT --kill-after=60 "$left" "$PIXI" run python scripts/gate_scoreboard.py --out "$OUT/$name.md" "$@" > "$OUT/$name.log" 2>&1
  log "stage $name exit $?"
}

# 1. SF1, every device: the random-suite figure the README quotes, and the first NVIDIA numbers on the current engine.
stage sf1-all --sf 1 --devices cpu,gpu,auto --repeats 3 --random 100
# 2. SF10 TPC-H, every device.
stage sf10-tpch --sf 10 --devices cpu,gpu,auto --repeats 3 --random 0
# 3. SF10 random suite, CPU (the 2026-11-06 run got 59 of 100 before its limit).
stage sf10-random-cpu --sf 10 --devices cpu --repeats 3 --random 100 --queries ""
log "done"
