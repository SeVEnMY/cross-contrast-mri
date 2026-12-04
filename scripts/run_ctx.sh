#!/bin/bash
# Through-plane context + anchor (context.py), second pod. From scratch,
# same recipe and sampling seed as the Task 2b seed-0 runs:
#   ctx3_anchor  W=3 window, anchor code   (main hypothesis)
#   ctx3_blind   W=3 window, no code       (context alone: identifiability control)
#   ctx0_anchor  2D, anchor code           (budget control for the fine-tuned anchor)
# then the paired val / test evaluation against the 2D blind / oracle / flag
# policies and the fine-tuned anchor net.
#
#   NW=12 setsid nohup bash scripts/run_ctx.sh > runs/ctx.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
NW=${NW:-12}
RUNS=${RUNS:-"ctx3_anchor ctx3_blind ctx0_anchor"}

run_step() {
  local name="$1"; shift
  echo "[ctx] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[ctx] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[ctx] WARNING: $name FAILED (exit $rc)"
  return $rc
}

for r in $RUNS; do
  run_step "train_$r" $PY train_ctx.py \
    --config "configs/nafnet32_${r}_seed0.yaml" --num-workers $NW
done
SPEC=nafnet32_anchorft_seed0:aft,nafnet32_ctx0_anchor_seed0:a2d,nafnet32_ctx3_blind_seed0:b25,nafnet32_ctx3_anchor_seed0:a25
PAIRS=a25:b25,a25:a2d,a25:aft,a2d:aft
for S in val test; do
  run_step "eval_$S" $PY eval_ctx.py --split $S --runs $SPEC --pairs $PAIRS \
    --tag _seed0 --num-workers $NW
done
echo "[ctx] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
