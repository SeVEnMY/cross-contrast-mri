#!/bin/bash
# Task 2 smoke test for the pod — CPU ONLY, so it cannot disturb a training
# run that owns the GPU. Run from a clone that is separate from the live
# /workspace/work tree (see TRAINING.md "Task 2"):
#
#   cd /workspace && { [ -d task2 ] || git clone -q -b claude/task2 \
#     "$(git -C work remote get-url origin)" task2; } && \
#     git -C task2 pull -q && bash task2/scripts/smoke_task2.sh
#
# Steps: corruption self-test on a real slice, dataloader throughput,
# a few CPU training steps in each mode (blind / oracle / inferred) with
# validation + checkpoint round-trip, the severity-grid evaluation, then
# the logs/metrics/images are pushed to the branch results/task2-smoke.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-train/bin/python}
DATA_SRC=${DATA_SRC:-/workspace/work/data}
OUT=runs/task2_smoke
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
[ -e data ] || ln -s "$DATA_SRC" data
mkdir -p "$OUT"
exec > >(tee "$OUT/smoke.log") 2>&1

FAILED=""
step() {
  local name="$1"; shift
  echo; echo "=== [$(date -u +%H:%M:%SZ)] $name"
  "$@"
  local rc=$?
  echo "=== $name exit $rc"
  [ $rc -eq 0 ] || FAILED="$FAILED $name"
}

echo "commit $(git rev-parse --short HEAD) on $(hostname), $(nproc) cpus"
free -g | sed -n 2p
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu \
  --format=csv,noheader 2>/dev/null
$PY -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"

FIRST_VAL=$(head -1 splits/val.txt)
step corruptions $PY corruptions.py --npz "data/slices/$FIRST_VAL.npz" \
  --out "$OUT/corruption_grid.png"
step loader_bench $PY scripts/bench_task2_loader.py --workers 4

for mode in blind oracle inferred; do
  step "train_$mode" $PY train_task2.py \
    --config "configs/nafnet32_task2_${mode}_seed0.yaml" \
    --run-name "smoke_task2_$mode" --device cpu --max-steps 6 \
    --batch-size 2 --num-workers 2 --limit-train-subjects 2 \
    --limit-val-subjects 1 --limit-val-items 12 --epochs 1 --no-lpips
done
step eval_inferred $PY eval_task2.py --run smoke_task2_inferred \
  --ckpt last.pt --limit-subjects 1 --limit-items 6 --device cpu \
  --batch-size 2 --num-workers 2

echo; echo "SMOKE RESULT: ${FAILED:+FAILED:$FAILED}${FAILED:-ALL STEPS PASSED}"

# ---- publish to the results branch (fresh orphan commit, force-pushed) ----
URL=$(git remote get-url origin)
TMP=$(mktemp -d)
(
  set -e
  git clone -q --depth 1 "$URL" "$TMP/r"
  cd "$TMP/r"
  git checkout -q --orphan results/task2-smoke
  git rm -rqf .
  cd - >/dev/null
  mkdir -p "$TMP/r/task2_smoke"
  cp "$OUT/smoke.log" "$OUT"/*.png "$TMP/r/task2_smoke/" 2>/dev/null || true
  for mode in blind oracle inferred; do
    d="runs/smoke_task2_$mode"
    [ -d "$d" ] || continue
    mkdir -p "$TMP/r/task2_smoke/$mode"
    cp "$d"/train.log "$d"/metrics.jsonl "$d"/*.json "$d"/samples/*.png \
      "$TMP/r/task2_smoke/$mode/" 2>/dev/null || true
  done
  cd "$TMP/r"
  git add -A -f .
  git -c user.name="pod-smoke" -c user.email="pod-smoke@users.noreply.github.com" \
    commit -q -m "Task 2 smoke results $(date -u +%Y-%m-%dT%H:%MZ)"
  git push -q -f origin results/task2-smoke
) && echo "PUBLISHED to branch results/task2-smoke" \
  || echo "PUBLISH FAILED - paste the lines above starting at 'SMOKE RESULT' back to Claude"
rm -rf "$TMP"
