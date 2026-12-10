#!/bin/bash
# Task 2 seed-0 chain (GPU). Sequential; a failed step is logged and the
# chain continues, except that a failed GPU smoke aborts everything.
#
#   1. GPU smoke: 50 steps of the inferred model with bf16 autocast + LPIPS
#      (the CPU smoke could not exercise this path)
#   2. Task 1 baselines re-scored under both metric masks (rescore_task1.sh)
#   3. train blind -> oracle -> inferred (20 epochs each, ~3 h each)
#   4. severity-grid evaluation of each, plus the Task 1 NAFNet seed 0 as
#      the no-corruption-augmentation reference
#
# Refuses to start while another job holds the GPU (FORCE=1 overrides).
# Launch detached from this clone's root:
#   setsid nohup bash scripts/run_task2_seed0.sh > runs/task2_seed0_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
WORK=${WORK:-/workspace/work}
[ -e data ] || ln -s "$WORK/data" data
mkdir -p runs

USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-0}" -gt 2000 ] && [ "${FORCE:-0}" != "1" ]; then
  echo "[chain] GPU already has ${USED} MiB in use - another job is running. Not starting."
  exit 1
fi

run_step() {
  local name="$1"; shift
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[chain] WARNING: $name FAILED (exit $rc)"
  return $rc
}

run_step gpu_smoke $PY train_task2.py \
  --config configs/nafnet32_task2_inferred_seed0.yaml \
  --run-name gpusmoke_task2_inferred --max-steps 50 --epochs 1 \
  --limit-train-subjects 12 --limit-val-subjects 2 \
  || { echo "[chain] ABORT: GPU smoke failed"; exit 1; }

run_step rescore_task1 bash scripts/rescore_task1.sh

for mode in blind oracle inferred; do
  run_step "train_$mode" $PY train_task2.py \
    --config "configs/nafnet32_task2_${mode}_seed0.yaml"
done
for mode in blind oracle inferred; do
  run_step "eval_$mode" $PY eval_task2.py \
    --run "nafnet32_task2_${mode}_seed0" --lpips-subjects 12
done
run_step eval_task1_reference $PY eval_task2.py --run nafnet32_task1_seed0 \
  --runs-dir "$WORK/runs" --data-root "$WORK" --lpips-subjects 12
echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
