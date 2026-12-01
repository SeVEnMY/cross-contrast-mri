#!/bin/bash
# Overnight part 2: wait for the run_overnight1.sh baseline chain to
# finish, then run the bounded SynDiff (T1<->T2) reproduction training
# via the pod-side helper external/run_syndiff.sh (SynDiff's own code
# stays in external/SynDiff, out of this repo — see TRAINING.md).
#
# Bounded run (see TRAINING.md "SynDiff" notes): 3,600 train slices
# (first ~40 train subjects, comparable to the authors' published IXI
# cohort) x 3 epochs = 10,800 steps at batch 1, sized from the measured
# >4.5 s/step (GPU-shared) smoke rate to finish within ~14 h worst case
# once it has the GPU to itself. EPOCHS=2 because SynDiff's train.py
# loops range(init_epoch, num_epoch+1), i.e. num_epoch+1 epochs.
#
# Launch detached from the project root:
#   setsid nohup bash scripts/run_overnight2_syndiff.sh > runs/overnight2_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
CHAIN_PID="${CHAIN_PID:-229552}"

echo "[chain2] $(date -u +%Y-%m-%dT%H:%M:%SZ) waiting for overnight1 chain (pid $CHAIN_PID)"
while kill -0 "$CHAIN_PID" 2>/dev/null; do sleep 60; done
while pgrep -f "train.py --config configs/" > /dev/null; do sleep 60; done
sleep 30
echo "[chain2] $(date -u +%Y-%m-%dT%H:%M:%SZ) overnight1 chain done - starting SynDiff T1<->T2"
EXP=syndiff_t1t2 EPOCHS=2 SAVE_EVERY=1 CKPT_EVERY=2 \
  DATA=/workspace/work/external/syndiff_data/T1_T2 \
  OUT=/workspace/work/external/syndiff_out \
  bash external/run_syndiff.sh > runs/syndiff_t1t2_launch.log 2>&1
echo "[chain2] $(date -u +%Y-%m-%dT%H:%M:%SZ) SynDiff done (exit $?) - overnight queue complete"
