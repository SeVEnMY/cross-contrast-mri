#!/bin/bash
# Data v2 retrain (prep_slices_v2.py: one rigid PD->T1 transform for the
# dual-echo pair). Every model and evaluation that enters the paper is
# redone on the re-registered stacks, with the v1 recipes, seeds and
# val-only fitting unchanged. One lane per chain:
#
#   s0         Task 2b seed 0: blind, oracle -> gating fit on val (tau) ->
#              anchor fine-tune + no-anchor control -> inferred ->
#              registration-residual + uncertainty fine-tunes -> seed-0
#              evaluations (val fits first, then test)
#   ctx        2.5D context runs (ctx3_anchor, ctx3_blind, ctx0_anchor),
#              then eval_ctx val/test once lane s0 has tau and the
#              fine-tuned anchor (marker files runs/.ok_<step>)
#   seeds      seeds 1 and 2: scripts/run_seeds12.sh
#   task1      Task 1 baselines (U-Net, NAFNet-32, seeds 0-2), the clean
#              scores on val and test (head and head_fov masks), and the
#              Task 1 NAFNet on the Task 2b test grid (reference row)
#   restormer2b   Restormer Task 2b blind + oracle (+ gating val/test)
#   restormer_t1  Restormer Task 1 and its clean val/test scores; with
#                 WAIT_LANES="s0 ctx" it starts once either of those lanes
#                 on the same pod has completed
#
#   LANE=s0 NW=10 setsid nohup bash scripts/run_v2.sh > runs/v2_s0.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
NW=${NW:-8}
LANE=${LANE:?set LANE to s0, ctx, seeds, task1, restormer2b or restormer_t1}
mkdir -p runs

run_step() {
  local name="$1"; shift
  echo "[v2:$LANE] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[v2:$LANE] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  if [ $rc -eq 0 ]; then touch "runs/.ok_$name"
  else echo "[v2:$LANE] WARNING: $name FAILED (exit $rc)"; fi
  return $rc
}

wait_ok() {
  for f in "$@"; do
    until [ -e "runs/.ok_$f" ]; do sleep 300; done
  done
}

[ -e splits/qc_v2.json ] || { echo "[v2] ABORT: no splits/qc_v2.json (data v2 not in place)"; exit 1; }

B=nafnet32_task2b_blind_seed0
O=nafnet32_task2b_oracle_seed0
I=nafnet32_task2b_inferred_seed0
A=nafnet32_anchorft_seed0
C=nafnet32_anchorft_ctrl_seed0
R=nafnet32_regresft_blind_seed0
U=nafnet32_unc_blind_seed0

case "$LANE" in
s0)
  for m in blind oracle; do
    run_step "train_${m}_s0" $PY train_task2.py \
      --config "configs/nafnet32_task2b_${m}_seed0.yaml" --num-workers $NW
  done
  run_step gating_val_s0 $PY eval_gating.py --blind $B --oracle $O --num-workers $NW
  run_step anchorft $PY finetune_anchor.py --run-name $A --num-workers $NW
  run_step anchorft_ctrl $PY finetune_anchor.py --run-name $C --no-anchor --num-workers $NW
  run_step train_inferred_s0 $PY train_task2.py \
    --config configs/nafnet32_task2b_inferred_seed0.yaml --num-workers $NW
  run_step regresft_s0 $PY finetune_regres.py --init blind --seed 0 --run-name $R \
    --num-workers $NW
  run_step unc_s0 $PY finetune_uncertainty.py --init blind --seed 0 --run-name $U \
    --num-workers $NW
  # validation: fits and val-only analyses
  for m in blind oracle inferred; do
    run_step "grid_val_${m}_s0" $PY eval_task2.py --run "nafnet32_task2b_${m}_seed0" \
      --lpips-subjects 12 --num-workers $NW
  done
  run_step anchor_val $PY eval_anchor.py --anchor $A --control $C --split val --tag _ft \
    --num-workers $NW
  run_step unc_val_s0 $PY eval_uncertainty_full.py --run $U --split val --num-workers $NW
  run_step calib_val_s0 $PY calib_analysis.py --run $U
  run_step designation_val $PY eval_designation.py --split val --num-workers $NW
  # test, with everything fitted on val
  for m in blind oracle inferred; do
    run_step "grid_test_${m}_s0" $PY eval_task2.py --run "nafnet32_task2b_${m}_seed0" \
      --split test --lpips-subjects 12 --num-workers $NW
  done
  run_step rcf_test_s0 $PY eval_r_counterfactual.py --run $O --split test --num-workers $NW
  run_step gating_test_s0 $PY eval_gating.py --split test --blind $B --oracle $O \
    --fit-from runs/gating_val.json --num-workers $NW
  run_step anchor_test $PY eval_anchor.py --anchor $A --control $C --split test --tag _ft \
    --num-workers $NW
  run_step unc_test_s0 $PY eval_uncertainty_full.py --run $U --split test \
    --fit-from runs/$U/eval_uncertainty_full_val.json --num-workers $NW
  run_step calib_all_s0 $PY calib_analysis.py --run $U
  ;;
ctx)
  for r in ctx3_anchor ctx3_blind ctx0_anchor; do
    run_step "train_$r" $PY train_ctx.py --config "configs/nafnet32_${r}_seed0.yaml" \
      --num-workers $NW
  done
  echo "[v2:ctx] $(date -u +%FT%TZ) waiting for tau and the fine-tuned anchor (lane s0)"
  wait_ok gating_val_s0 anchorft
  SPEC=$A:aft,nafnet32_ctx0_anchor_seed0:a2d,nafnet32_ctx3_blind_seed0:b25,nafnet32_ctx3_anchor_seed0:a25
  PAIRS=a25:b25,a25:a2d,a25:aft,a2d:aft
  for S in val test; do
    run_step "ctx_$S" $PY eval_ctx.py --split $S --runs $SPEC --pairs $PAIRS \
      --tag _seed0 --num-workers $NW
  done
  ;;
seeds)
  PY=$PY SEEDS=${SEEDS:-"1 2"} bash scripts/run_seeds12.sh
  ;;
task1)
  for s in 0 1 2; do
    for m in unet nafnet32; do
      run_step "train_${m}_task1_s$s" $PY train.py --config "configs/${m}_task1_seed$s.yaml"
    done
  done
  for s in 0 1 2; do
    for m in unet nafnet32; do
      for sp in val test; do
        for mask in head head_fov; do
          run_step "rescore_${m}_task1_s${s}_${sp}_$mask" $PY eval_task2.py \
            --run "${m}_task1_seed$s" --only-clean --split $sp --mask $mask \
            --num-workers $NW
        done
      done
    done
  done
  run_step grid_test_task1_ref $PY eval_task2.py --run nafnet32_task1_seed0 --split test \
    --lpips-subjects 12 --num-workers $NW
  ;;
restormer2b)
  RB=restormer_task2b_blind_seed0
  RO=restormer_task2b_oracle_seed0
  for m in blind oracle; do
    run_step "train_restormer_$m" $PY train_task2.py \
      --config "configs/restormer_task2b_${m}_seed0.yaml" --no-lpips --num-workers $NW
  done
  run_step gating_val_restormer $PY eval_gating.py --blind $RB --oracle $RO \
    --tag _restormer --num-workers $NW
  run_step gating_test_restormer $PY eval_gating.py --split test --blind $RB --oracle $RO \
    --fit-from runs/gating_val_restormer.json --tag _restormer --num-workers $NW
  ;;
restormer_t1)
  if [ -n "${WAIT_LANES:-}" ]; then
    echo "[v2:$LANE] $(date -u +%FT%TZ) waiting for one of: $WAIT_LANES"
    until for l in $WAIT_LANES; do
            grep -q "lane complete" "runs/v2_$l.log" 2>/dev/null && break
          done; do sleep 300; done
  fi
  run_step train_restormer_task1 $PY train.py --config configs/restormer_task1_seed0.yaml
  for sp in val test; do
    for mask in head head_fov; do
      run_step "rescore_restormer_task1_${sp}_$mask" $PY eval_task2.py \
        --run restormer_task1_seed0 --only-clean --split $sp --mask $mask --num-workers $NW
    done
  done
  ;;
*) echo "unknown LANE=$LANE"; exit 1 ;;
esac
echo "[v2:$LANE] $(date -u +%Y-%m-%dT%H:%M:%SZ) lane complete"
