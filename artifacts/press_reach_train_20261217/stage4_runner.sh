#!/bin/bash
# Stage 4 (PROTOCOL.md §6), one job at a time in the fifth process slot:
#   1. the references, once: scripted (slide and 8 mm press, scripted_positive_only, library_only) and
#      baselines (unsupported, waiting_only), on the test scenes 9200-9249;
#   2. every finished training run under RUNS (its summary.json exists), as it appears, until EXPECTED
#      runs are done.
# A job that fails leaves <out>.failed and is not retried. Outputs are never overwritten.
# Run from the repository root: setsid nohup bash <this> <runs dir> <out dir> <expected> &
set -u
cd /workspace/inverse-skills-dev
export PYTHONNOUSERSITE=1 PYTHONPATH=scripts
RUNS=$1; OUT=$2; EXPECTED=$3
LOGS=artifacts/press_reach_train_20261217/logs
mkdir -p "$OUT" "$LOGS"

job() {   # job <out file> <log name> <arguments...>
  local out=$1 log=$2; shift 2
  [ -e "$out" ] || [ -e "$out.failed" ] && return
  echo "$(date '+%F %T') start $out"
  if python scripts/press_reach_stage4.py "$@" --out "$out" > "$LOGS/$log.log" 2>&1; then
    echo "$(date '+%F %T') done $out"
  else
    touch "$out.failed"; echo "$(date '+%F %T') FAILED $out (see $LOGS/$log.log)"
  fi
}

REF=artifacts/press_reach_train_20261217/stage4
mkdir -p "$REF"
job "$REF/references_scripted.json" stage4_references_scripted scripted
job "$REF/references_baselines.json" stage4_references_baselines baselines

while true; do
  for summary in "$RUNS"/*/summary.json; do
    [ -e "$summary" ] || continue
    run=$(dirname "$summary"); name=$(basename "$run" | sed 's/_[0-9]*$//')
    job "$OUT/$name.json" "stage4_$(basename "$RUNS")_$name" policy "$run"
  done
  finished=$(ls "$OUT"/*_seed*.json "$OUT"/*_seed*.json.failed 2>/dev/null | wc -l)
  [ "$finished" -ge "$EXPECTED" ] && { echo "$(date '+%F %T') all $EXPECTED runs done"; exit 0; }
  sleep 300
done
