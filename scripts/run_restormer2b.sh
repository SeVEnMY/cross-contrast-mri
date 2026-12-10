#!/bin/bash
# Restormer backbone check for the Task 2b headline (agreed scope: blind +
# oracle, seed 0, then the misalignment / gating evaluation on val and test
# with the threshold fitted on val; no full grid). Queued behind the context
# chain (run_ctx.sh): Restormer is ~10x heavier per step than NAFNet-32, and
# sharing the GPU would more than double the time to the context results,
# so it starts when that chain reports completion (no idle gap either way).
#
#   setsid nohup bash scripts/run_restormer2b.sh > runs/restormer2b.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
NW=${NW:-10}
WAIT_CMD=${WAIT_CMD:-'grep -q "chain complete" runs/ctx.log'}

run_step() {
  local name="$1"; shift
  echo "[restormer] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[restormer] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[restormer] WARNING: $name FAILED (exit $rc)"
  return $rc
}

until eval "$WAIT_CMD" 2>/dev/null; do sleep 120; done
B=restormer_task2b_blind_seed0
O=restormer_task2b_oracle_seed0
for m in blind oracle; do
  run_step "train_$m" $PY train_task2.py \
    --config "configs/restormer_task2b_${m}_seed0.yaml" --no-lpips \
    --num-workers $NW
done
run_step gating_val $PY eval_gating.py --blind $B --oracle $O \
  --tag _restormer --num-workers $NW
run_step gating_test $PY eval_gating.py --split test --blind $B --oracle $O \
  --fit-from runs/gating_val_restormer.json --tag _restormer --num-workers $NW
echo "[restormer] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
