#!/bin/bash
# Seed 1 for the 2.5D anchor network (a25) and the hybrid with the stricter
# re-selection gate: the robustness check for the paper's correction result.
# Same recipe as seed 0, with seed 1 throughout:
#   1. a25 seed 1 trained from scratch (configs/nafnet32_ctx3_anchor_seed1.yaml);
#   2. hybrid evaluation on val and test with the seed-1 2D blind / oracle
#      networks and the seed-1 LOSO threshold (results/v2/gating_val_seed1.json);
#   3. the stricter gate refitted on val by the seed-0 rule, and the seed-0
#      gate applied unchanged (--fixed). The evaluation items are those of
#      seed 0, so the seed-0 MI margins (runs/mi_margin_*.npz) are reused;
#      fit_reselect_gate.py checks that items and MI picks agree.
#
#   setsid nohup bash scripts/run_seed1_hyb.sh > runs/seed1_hyb.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
NW=${NW:-8}
A=nafnet32_ctx3_anchor_seed1

run_step() {
  local name="$1"; shift
  echo "[s1] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[s1] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[s1] WARNING: $name FAILED (exit $rc)"
  return $rc
}

if ! grep -q SUMMARY "runs/$A/train.log" 2>/dev/null; then
  run_step train_a25_s1 $PY train_ctx.py --config "configs/$A.yaml" \
    --num-workers $NW || exit 1
fi
for S in val test; do
  [ -e "runs/ctx_${S}_hyb_s1.npz" ] && { echo "[s1] skip hyb_$S (done)"; continue; }
  run_step "hyb_$S" $PY eval_ctx.py --split $S --runs "$A:a25" --hybrid a25 \
    --blind nafnet32_task2b_blind_seed1 --oracle nafnet32_task2b_oracle_seed1 \
    --tau-from results/v2/gating_val_seed1.json --tag _hyb_s1 \
    --num-workers $NW || exit 1
done
run_step gate_s1 $PY scripts/fit_reselect_gate.py --tag _hyb_s1 \
  --fixed 0.22185763120651247,0.0042504072189331055 \
  --out runs/hybrid_gate2_seed1.txt --json-out runs/hybrid_gate2_seed1.json
echo "[s1] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
