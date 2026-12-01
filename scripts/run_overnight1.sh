#!/bin/bash
# Overnight Task 1 baseline-completion queue, sequential on the pod
# (sequential keeps step times uncontended and comparable). Unlike
# run_week1.sh, this chain CONTINUES to the next run even if one fails;
# every run's exit code is logged so failures are visible in the morning.
# Order: U-Net seeds 1-2, NAFNet-width32 seeds 1-2, Restormer seed 0.
# Launch detached from the project root:
#   setsid nohup bash scripts/run_overnight1.sh > runs/overnight1_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=/workspace/venv-train/bin/python

run_one() {
  local cfg="$1" name="$2"
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  $PY train.py --config "$cfg"
  local rc=$?
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  if [ $rc -ne 0 ]; then
    echo "[chain] WARNING: $name FAILED (exit $rc) - continuing with next run"
  fi
}

run_one configs/unet_task1_seed1.yaml unet_task1_seed1
run_one configs/unet_task1_seed2.yaml unet_task1_seed2
run_one configs/nafnet32_task1_seed1.yaml nafnet32_task1_seed1
run_one configs/nafnet32_task1_seed2.yaml nafnet32_task1_seed2
run_one configs/restormer_task1_seed0.yaml restormer_task1_seed0
echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
