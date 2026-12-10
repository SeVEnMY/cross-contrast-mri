#!/bin/bash
# Re-score the Task 1 baselines on the val split under the common-FOV
# metric mask (head_fov) AND the original mask (head), clean inputs, no
# retraining. Needs the GPU (full val split x 3 targets per checkpoint):
# run it only when no training owns the GPU.
#
#   bash /workspace/task2/scripts/rescore_task1.sh            # all Task 1 runs
#   bash /workspace/task2/scripts/rescore_task1.sh unet_task1_seed0
#
# Uses best.pt as selected during training (i.e. selected under the
# original `head` mask — to be stated in the paper). Writes
# <runs>/<run>/eval_task2_val_<mask>_clean.json and a summary to
# runs/rescore_task1.log in this clone. The `head` pass must reproduce the
# training-time best-epoch PSNR/SSIM: that is the check that this
# evaluation path is equivalent to train.py's.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
WORK=${WORK:-/workspace/work}
DEVICE=${DEVICE:-cuda}
mkdir -p runs
RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then
  RUNS=(unet_task1_seed0 unet_task1_seed1 unet_task1_seed2
        nafnet32_task1_seed0 nafnet32_task1_seed1 nafnet32_task1_seed2
        restormer_task1_seed0)
fi
{
for run in "${RUNS[@]}"; do
  [ -f "$WORK/runs/$run/best.pt" ] || { echo "SKIP $run (no best.pt)"; continue; }
  for mask in head head_fov; do
    echo "### $run mask=$mask"
    $PY eval_task2.py --run "$run" --runs-dir "$WORK/runs" --data-root "$WORK" \
      --only-clean --mask "$mask" --device "$DEVICE" || echo "FAILED $run $mask"
  done
done
} 2>&1 | tee runs/rescore_task1.log
