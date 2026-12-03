#!/bin/bash
# Task 2b seed-0 chain (GPU): the "is reliability useful when the corruption
# is not identifiable from the inputs?" experiment. Five corruption families
# (the four image artifacts + through-plane misalignment), fixed reliability
# head (BCE on logits, detached).
#
#   1. how different neighbouring slices are (context for the new family)
#   2. GPU smoke: 50 steps, inferred
#   3. train blind -> oracle -> inferred (20 epochs, ~2.8 h each)
#   4. 5 x 3 severity-grid evaluation of each + the Task 1 NAFNet reference
#
#   setsid nohup bash scripts/run_task2b_seed0.sh > runs/task2b_seed0_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
WORK=${WORK:-/workspace/work}
[ -e data ] || ln -s "$WORK/data" data
mkdir -p runs

$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "[chain] ABORT: CUDA not available to new processes"; exit 1; }
USED=$($PY -c "import torch; f,t=torch.cuda.mem_get_info(); print(int((t-f)/2**20))")
if [ "${USED:-0}" -gt 2000 ] && [ "${FORCE:-0}" != "1" ]; then
  echo "[chain] GPU already has ${USED} MiB in use - another job is running. Not starting."
  exit 1
fi

run_step() {
  local name="$1"; shift
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) starting $name"
  "$@"
  local rc=$?
  echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) $name done (exit $rc)"
  [ $rc -eq 0 ] || echo "[chain] WARNING: $name FAILED (exit $rc)"
  return $rc
}

run_step neighbour_stats $PY - <<'PYEOF'
import numpy as np
from data import _SliceStore, brain_mask, read_split, CONTRASTS
st = _SliceStore("data/slices", read_split("splits/val.txt")[:6])
for k in (1, 2, 3):
    e = []
    for i in range(0, len(st), 7):
        s = st.slice_contrasts(i)
        for c in range(3):
            nb = st.neighbor(i, c, k)
            m = brain_mask(s[c])
            if nb is not None and m.sum() > 500:
                e.append(np.sqrt(((nb - s[c]) ** 2)[m].mean()))
    print(f"MISALIGN offset {k} slice(s): mean foreground RMSE vs aligned slice "
          f"{np.mean(e):.3f} (n={len(e)}); image artifacts at severe: 0.13-0.35")
PYEOF

run_step gpu_smoke $PY train_task2.py \
  --config configs/nafnet32_task2b_inferred_seed0.yaml \
  --run-name gpusmoke_task2b_inferred --max-steps 50 --epochs 1 \
  --limit-train-subjects 12 --limit-val-subjects 2 \
  || { echo "[chain] ABORT: GPU smoke failed"; exit 1; }

for mode in blind oracle inferred; do
  run_step "train_$mode" $PY train_task2.py \
    --config "configs/nafnet32_task2b_${mode}_seed0.yaml"
done
for mode in blind oracle inferred; do
  run_step "eval_$mode" $PY eval_task2.py \
    --run "nafnet32_task2b_${mode}_seed0" --lpips-subjects 12
done
run_step eval_task1_reference $PY eval_task2.py --run nafnet32_task1_seed0 \
  --runs-dir "$WORK/runs" --data-root "$WORK" --lpips-subjects 12
echo "[chain] $(date -u +%Y-%m-%dT%H:%M:%SZ) chain complete"
