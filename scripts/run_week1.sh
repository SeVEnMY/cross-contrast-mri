#!/bin/bash
# Week-1 Task 1 baselines, run sequentially on the pod (sequential keeps
# step times uncontended and comparable; total ~4.1 hr at measured step
# times). Launch detached from the project root:
#   setsid nohup bash scripts/run_week1.sh > runs/week1_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=/workspace/venv-train/bin/python
echo "[chain] $(date -u +%H:%M:%S) starting unet_task1_seed0"
$PY train.py --config configs/unet_task1_seed0.yaml
echo "[chain] $(date -u +%H:%M:%S) unet done (exit $?), starting nafnet32_task1_seed0"
$PY train.py --config configs/nafnet32_task1_seed0.yaml
echo "[chain] $(date -u +%H:%M:%S) nafnet done (exit $?), chain complete"
