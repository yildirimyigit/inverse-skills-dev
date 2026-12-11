#!/bin/bash
# The second attempt, in the order PROTOCOL_V2.md §3 fixes, never more than 5 processes at once:
#   1. the 4 main runs ("with_fences", SAC seeds 0-3), together;
#   2. the 4 "target_only" runs, together. Beside them, one at a time: the main runs' Stage 3 tests
#      (the budget rule needs only the main runs) and their Stage 4 (full, positive_only, relearned);
#   3. the "target_only" tests and Stage 4 (full), the references, and the complete-restoration
#      curves of all 8 runs, 4 at a time.
# Run from the repository root: bash artifacts/socketpeg_20261211/v2_curriculum/run_v2.sh
set -u
cd /workspace/inverse-skills-dev
V=artifacts/socketpeg_20261211/v2_curriculum
export PYTHONNOUSERSITE=1
mkdir -p $V/T_training $V/T_test $V/E_stage4 $V/E_curves $V/logs
TEST=$(seq -s, 4000 4049)
CURVE=$(python -c "print(','.join(str(k) for k in [*range(5000, 60001, 5000), *range(70000, 150001, 10000)]))")

train() {
  for s in 0 1 2 3; do
    python scripts/socket_stage3_train_v2.py --seed $s --reward $1 --out-dir $V/T_training \
      > $V/logs/train_$1_seed$s.log 2>&1 &
    sleep 2
  done
}

selected() {   # the checkpoint the budget rule selected for a run, from its test record
  python -c "import json,sys; print(json.load(open(sys.argv[1]))['selected']['checkpoint'])" $V/T_test/test_$1.json
}

evaluate() {   # $1 run folder, $2 conditions: the Stage 3 test, then Stage 4
  name=$(basename $1 | sed 's/_[0-9]*$//')
  python scripts/socket_stage3_test.py $1 --out-dir $V/T_test > $V/logs/test_$name.log 2>&1
  python scripts/socket_stage4_execute.py policy $1 --checkpoint $(selected $name) --conditions $2 --seeds $TEST \
    --out $V/E_stage4/stage4_$name.json > $V/logs/stage4_$name.log 2>&1
}

echo "$(date) 1: main runs"
train with_fences
wait

echo "$(date) 2: target_only runs; beside them, the main runs' tests and Stage 4"
train target_only
for run in $V/T_training/with_fences_seed*; do
  evaluate $run full,positive_only,relearned
done
wait

echo "$(date) 3: the rest, 4 at a time"
export V TEST CURVE
export -f evaluate selected
{
  for run in $V/T_training/target_only_seed*; do echo "evaluate $run full"; done
  echo "python scripts/socket_stage4_execute.py scripted --seeds $TEST --out $V/E_stage4/stage4_scripted.json > $V/logs/stage4_scripted.log 2>&1"
  for run in $V/T_training/*_seed*; do
    name=$(basename $run | sed 's/_[0-9]*$//')
    echo "python scripts/socket_stage4_execute.py curve $run --curve-interactions $CURVE --out $V/E_curves/curve_$name.json > $V/logs/curve_$name.log 2>&1"
  done
} | xargs -P 4 -I{} bash -c "{}"
echo "$(date) done"
