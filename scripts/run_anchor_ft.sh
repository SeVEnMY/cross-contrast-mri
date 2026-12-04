#!/usr/bin/env bash
# Anchor-conditioned fine-tune probe on seed 0: the anchor run, the
# no-anchor control (same data and steps, code held at zero), then the
# paired evaluation on val and test (tau from the seed-0 val gating fit).
#   setsid nohup bash scripts/run_anchor_ft.sh > runs/anchor_ft.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
# shares the GPU with the seeds chain: small micro-batches, no fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FT="--batch-size 8 --accum 2"
log() { echo "[anchor] $(date -u +%FT%TZ) $*"; }
A=nafnet32_anchorft_seed0
C=nafnet32_anchorft_ctrl_seed0
log "start $A"
python finetune_anchor.py --run-name $A $FT || { log "FAILED $A"; exit 1; }
log "start $C"
python finetune_anchor.py --run-name $C --no-anchor $FT || { log "FAILED $C"; exit 1; }
for S in val test; do
  log "eval $S"
  python eval_anchor.py --anchor $A --control $C --split $S --tag _ft --batch-size 16 \
    || { log "FAILED eval $S"; exit 1; }
done
log "all done"
