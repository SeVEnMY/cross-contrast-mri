#!/bin/bash
# Seeds 1 and 2 for the models that enter the paper (NAFNet-width32):
# Task 2b blind + oracle, then the uncertainty head (registration-residual
# fine-tune of blind, then the Laplace-scale fine-tune), then the headline
# evaluations. Thresholds / rules / calibration are refitted on validation
# for each seed and applied to test, exactly as for seed 0.
#
#   setsid nohup bash scripts/run_seeds12.sh > runs/seeds12.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
SEEDS=${SEEDS:-"1 2"}

run_step() {
  local name="$1"; shift
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[chain] WARNING: $name FAILED (exit $rc)"
  return $rc
}

for s in $SEEDS; do
  B=nafnet32_task2b_blind_seed$s
  O=nafnet32_task2b_oracle_seed$s
  U=nafnet32_unc_blind_seed$s
  for m in blind oracle; do
    run_step "train_${m}_s$s" $PY train_task2.py \
      --config "configs/nafnet32_task2b_${m}_seed$s.yaml"
  done
  run_step "regresft_s$s" $PY finetune_regres.py --init blind --seed $s \
    --run-name nafnet32_regresft_blind_seed$s
  run_step "unc_s$s" $PY finetune_uncertainty.py --init blind --seed $s \
    --run-name $U
  for m in blind oracle; do
    run_step "grid_test_${m}_s$s" $PY eval_task2.py \
      --run "nafnet32_task2b_${m}_seed$s" --split test --lpips-subjects 12
  done
  run_step "rcf_test_s$s" $PY eval_r_counterfactual.py --run $O --split test
  run_step "gating_val_s$s" $PY eval_gating.py --blind $B --oracle $O \
    --tag _seed$s
  run_step "gating_test_s$s" $PY eval_gating.py --split test --blind $B \
    --oracle $O --fit-from runs/gating_val_seed$s.json --tag _seed$s
  run_step "unc_val_s$s" $PY eval_uncertainty_full.py --run $U --split val
  run_step "unc_test_s$s" $PY eval_uncertainty_full.py --run $U --split test \
    --fit-from runs/$U/eval_uncertainty_full_val.json
  run_step "calib_s$s" $PY calib_analysis.py --run $U
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) seed $s complete"
done
echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
