#!/bin/bash
# Seed-0 finalisation chain (eval only, no training):
#   1. false-designation cost by flagged source / contrast (val)
#   2. uncertainty eval on val again, now saving pixel samples
#   3. calibration of b / TTA / LOSO intervals on equal terms (val)
#   4. TEST split, everything fitted on val beforehand:
#      Task 2b grids (blind / oracle / inferred) + Task 1 reference,
#      counterfactual r, uncertainty eval, gating; calibration report
#
#   setsid nohup bash scripts/run_finalize_seed0.sh > runs/finalize_seed0.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
WORK=${WORK:-/workspace/work}
UNC=runs/nafnet32_unc_blind_seed0

run_step() {
  local name="$1"; shift
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[chain] WARNING: $name FAILED (exit $rc)"
  return $rc
}

run_step designation_val $PY eval_designation.py --split val
run_step unc_val $PY eval_uncertainty_full.py --split val
run_step calib_val $PY calib_analysis.py

for mode in blind oracle inferred; do
  run_step "grid_test_$mode" $PY eval_task2.py \
    --run "nafnet32_task2b_${mode}_seed0" --split test --lpips-subjects 12
done
run_step grid_test_task1 $PY eval_task2.py --run nafnet32_task1_seed0 \
  --runs-dir "$WORK/runs" --data-root "$WORK" --split test --lpips-subjects 12
run_step rcf_test $PY eval_r_counterfactual.py \
  --run nafnet32_task2b_oracle_seed0 --split test
run_step unc_test $PY eval_uncertainty_full.py --split test \
  --fit-from "$UNC/eval_uncertainty_full_val.json"
run_step gating_test $PY eval_gating.py --split test \
  --fit-from runs/gating_val.json
run_step calib_all $PY calib_analysis.py
echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
