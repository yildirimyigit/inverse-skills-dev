#!/bin/bash
# Resuming the second attempt after the machine rebooted (2026-12-11, about 21:30 UTC) and killed
# run_v2.sh during its first phase.
#   * main seeds 0 and 1 had finished; their records are kept;
#   * main seeds 2 and 3 had stopped after their 145,000-interaction checkpoint, before writing
#     their summaries. Their folders are kept in T_interrupted/ with their validation lines, and
#     their console logs as logs/*.interrupted_by_reboot.log.
# Nothing in the protocol changes. Seeds 2 and 3 train again from the start with the same SAC
# seeds; rerun_check.py then compares their checkpoints with the interrupted ones.
# Only the order of the work differs from run_v2.sh, and never more than 5 processes run at once:
#   1. main seeds 2-3 and "target only" seeds 0-2, together;
#   2. "target only" seed 3; beside it, 4 at a time: the Stage 3 tests and Stage 4 of the 7 finished
#      runs, the references, and their complete-restoration curves;
#   3. "target only" seed 3's test, Stage 4 and curve.
# Run from the repository root: bash artifacts/socketpeg_20261211/v2_curriculum/resume_v2.sh
set -u
cd /workspace/inverse-skills-dev
V=artifacts/socketpeg_20261211/v2_curriculum
export PYTHONNOUSERSITE=1
mkdir -p $V/T_training $V/T_test $V/E_stage4 $V/E_curves $V/logs
TEST=$(seq -s, 4000 4049)
CURVE=$(python -c "print(','.join(str(k) for k in [*range(5000, 60001, 5000), *range(70000, 150001, 10000)]))")

train() {   # $1 reward, $2 seed
  python scripts/socket_stage3_train_v2.py --seed $2 --reward $1 --out-dir $V/T_training \
    > $V/logs/train_$1_seed$2.log 2>&1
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

curve() {   # $1 run folder
  name=$(basename $1 | sed 's/_[0-9]*$//')
  python scripts/socket_stage4_execute.py curve $1 --curve-interactions $CURVE --out $V/E_curves/curve_$name.json \
    > $V/logs/curve_$name.log 2>&1
}

export V TEST CURVE
export -f evaluate selected curve

echo "$(date) 1: main seeds 2-3 again, target_only seeds 0-2"
for job in "with_fences 2" "with_fences 3" "target_only 0" "target_only 1" "target_only 2"; do
  train $job &
  sleep 2
done
wait

echo "$(date) 2: target_only seed 3; beside it, the finished runs' evaluations, 4 at a time"
train target_only 3 &
last=$!
{
  for run in $V/T_training/with_fences_seed*; do echo "evaluate $run full,positive_only,relearned"; done
  for run in $V/T_training/target_only_seed[012]_*; do echo "evaluate $run full"; done
  echo "python scripts/socket_stage4_execute.py scripted --seeds $TEST --out $V/E_stage4/stage4_scripted.json > $V/logs/stage4_scripted.log 2>&1"
  for run in $V/T_training/with_fences_seed* $V/T_training/target_only_seed[012]_*; do echo "curve $run"; done
} | xargs -P 4 -I{} bash -c "{}"
wait $last

echo "$(date) 3: target_only seed 3's evaluations"
run=$(ls -d $V/T_training/target_only_seed3_*)
evaluate $run full &
curve $run &
wait
echo "$(date) done"
