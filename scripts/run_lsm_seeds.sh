#!/bin/bash
# Seeds 1 and 2 of the slice matcher (GPU pod with the archive volume): check and extract the
# archives, train both seeds with the recipe of seed 0, evaluate seeds 0-2 on test with a25
# seeds 0 and 1 (scripts/eval_lsm_seeds.py), summarise, back up to lsm_seeds_v2.tar, and stop
# the pod 20 min after the backup if nobody has terminated it.
#   setsid nohup bash scripts/run_lsm_seeds.sh > /root/lsm_seeds.log 2>&1 < /dev/null &
set -o pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
A=/workspace/ccmri_v2
W=/root/lsmseeds
OUT=/root/out
mkdir -p $W/runs $W/data $OUT && cd $W
declare -A P
stamp() { echo "== $1 $(date -u +%H:%M:%SZ)"; }
stop_pod() { cd /; sleep "$1"; runpodctl stop pod "$RUNPOD_POD_ID"; }
fail() { echo "CHAIN_FAIL: $1"; backup; stop_pod 1200; exit 1; }
backup() {
  stamp backup
  local K=/root/pack/lsm_seeds_v2
  rm -rf /root/pack; mkdir -p $K/runs $K/scripts
  for s in 1 2; do if [ -d runs/lsm_seed$s ]; then cp -r runs/lsm_seed$s $K/runs/; fi; done
  for f in runs/lsmseeds_test* runs/lsm_seeds.* runs/*.out /root/lsm_seeds.log; do
    if [ -f $f ]; then cp $f $K/runs/; fi; done
  cp slice_match.py $K/; cp scripts/eval_lsm_seeds.py scripts/lsm_seeds_summary.py scripts/run_lsm_seeds.sh $K/scripts/
  (cd $K && find . -type f | sort | xargs sha256sum > /tmp/M && mv /tmp/M MANIFEST.txt)
  tar -cf $A/lsm_seeds_v2.tar.part -C /root/pack lsm_seeds_v2 && mv $A/lsm_seeds_v2.tar.part $A/lsm_seeds_v2.tar
  (cd $A && grep -v ' lsm_seeds_v2.tar$' SHA256SUMS > /tmp/S; sha256sum lsm_seeds_v2.tar >> /tmp/S; cp /tmp/S SHA256SUMS
   grep -q '^lsm_seeds_v2.tar' README.txt || echo "lsm_seeds_v2.tar: slice matcher seeds 1 and 2 (last.pt, train.log), per-item test results of matcher seeds 0-2 with a25 seeds 0-1, summary, code, logs, MANIFEST" >> README.txt
   grep ' lsm_seeds_v2.tar$' SHA256SUMS > /tmp/s2 && sha256sum -c /tmp/s2 && echo BACKUP_OK)
}
( sleep 12600; runpodctl stop pod "$RUNPOD_POD_ID" ) &      # cap: 3.5 h

stamp machine
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python --version; nproc
echo "MEM $(cat /sys/fs/cgroup/memory.max) CPU $(cat /sys/fs/cgroup/cpu.max)"
python -c "import scipy, yaml, PIL" 2>/dev/null || pip install -q scipy pyyaml pillow
python -c "import torch, scipy, yaml, PIL, numpy; print('torch', torch.__version__, torch.cuda.is_available(), 'numpy', numpy.__version__)" || fail imports
Q=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
NW=$(nproc); if [ "$Q" -gt 0 ] && [ "$Q" -lt "$NW" ]; then NW=$Q; fi
if [ "$NW" -gt 24 ]; then NW=24; fi
echo "loader workers $NW"

stamp "archive hashes"
grep -E ' (slices_v2|pod2_v2|hyb_v2|gate2_v2|lsm_v2|lsm_test_v2|seed1hyb_v2|full_mi_v2)\.tar$' $A/SHA256SUMS > /tmp/sums
[ "$(wc -l < /tmp/sums)" -eq 8 ] || fail "archives missing in SHA256SUMS"
(cd $A && xargs -P 4 -d '\n' -I{} sh -c 'echo "{}" | sha256sum -c -' < /tmp/sums) || fail hashes
stamp extract
cp $R/*.py $W/ && cp -r $R/scripts $R/configs $R/splits $W/ && mkdir -p results && cp -r $R/results/v2 results/
tar -xf $A/slices_v2.tar -C $W & SL=$!
T=$(mktemp -d)
for f in hyb_v2 gate2_v2 lsm_v2 lsm_test_v2 full_mi_v2; do tar -xf $A/$f.tar -C $T; done
tar -xf $A/pod2_v2.tar -C $T --wildcards '*nafnet32_ctx3_anchor_seed0/best.pt'
tar -xf $A/seed1hyb_v2.tar -C $T --wildcards '*nafnet32_ctx3_anchor_seed1/best.pt' '*ctx_test_hyb_s1.*' '*hybrid_gate2_seed1.json'
get() { local n; n=$(find $T -path "*$1" -type f | sort | head -1); [ -n "$n" ] || fail "no $1"; mkdir -p "$(dirname "$2")"; cp "$n" "$2"; }
get ctx_test_hyb.npz runs/ctx_test_hyb.npz; get ctx_test_hyb.json runs/ctx_test_hyb.json
get ctx_test_hyb_s1.npz runs/ctx_test_hyb_s1.npz; get ctx_test_hyb_s1.json runs/ctx_test_hyb_s1.json
get hybrid_gate2_seed1.json runs/hybrid_gate2_seed1.json
get mi_margin_test.npz runs/mi_margin_test.npz; get runs/lsm_test.npz runs/lsm_test.npz
get full_tables_test.npz runs/full_tables_test.npz
get lsm_seed0/last.pt runs/lsm_seed0/last.pt
for s in 0 1; do get nafnet32_ctx3_anchor_seed$s/best.pt runs/nafnet32_ctx3_anchor_seed$s/best.pt; done
wait $SL || fail slices
ln -sfn slices_v2 data/slices; ls data/slices/ | wc -l
sha256sum runs/lsm_seed0/last.pt runs/nafnet32_ctx3_anchor_seed*/best.pt slice_match.py scripts/eval_lsm_seeds.py | cut -c1-16,65-
sha256sum runs/lsm_seed0/last.pt | grep -q ^07ebf235a323254a || fail "matcher seed 0 hash"
sha256sum runs/nafnet32_ctx3_anchor_seed0/best.pt | grep -q ^a0588c48500f23a5 || fail "a25 seed 0 hash"

stamp "train seeds 1 and 2"
# each run keeps the training slices in memory (about 8 GB): side by side only where it fits
MEM=$(cat /sys/fs/cgroup/memory.max); PAR=0
if [ "$MEM" = max ] || [ "$MEM" -gt 40000000000 ]; then PAR=1; fi
for s in 1 2; do
  python slice_match.py --run lsm_seed$s --seed $s --steps 6000 --batch-size 32 --num-workers $((PAR ? NW / 2 : NW)) > runs/train_s$s.out 2>&1 &
  P[$s]=$!
  if [ $PAR -eq 0 ]; then wait ${P[$s]} || fail "train seed $s: $(tail -2 runs/train_s$s.out | cut -c1-300)"; stamp "seed $s trained"; fi
done
if [ $PAR -eq 1 ]; then
  for s in 1 2; do wait ${P[$s]} || fail "train seed $s: $(tail -2 runs/train_s$s.out | cut -c1-300)"; done
fi
grep -h -E "SUMMARY|step 6000/" runs/train_s*.out | cut -c1-250

stamp "eval test"
python scripts/eval_lsm_seeds.py --split test --num-workers $NW \
  --lsm runs/lsm_seed0/last.pt runs/lsm_seed1/last.pt runs/lsm_seed2/last.pt \
  --a25 nafnet32_ctx3_anchor_seed0:_hyb:1 nafnet32_ctx3_anchor_seed1:_hyb_s1:0 2>&1 | tee runs/eval_seeds.out \
  || fail "eval"
grep -q LSM_SEEDS_EVAL_OK runs/eval_seeds.out || fail "eval incomplete"
stamp summary
python scripts/lsm_seeds_summary.py --runs runs --tables runs/full_tables_test.npz --full results/v2/full_mi.json \
  --gate1 runs/hybrid_gate2_seed1.json --out runs/lsm_seeds > runs/lsm_seeds.txt 2> runs/summary.out || fail "summary: $(tail -2 runs/summary.out)"
cat runs/lsm_seeds.txt
backup
cp runs/lsm_seeds.txt runs/lsm_seeds.json runs/lsmseeds_test.json runs/lsm_seed1/train.log $OUT/ 2>/dev/null
cp runs/lsm_seed2/train.log $OUT/train_s2.log; sha256sum $OUT/*
stamp ALL_DONE
stop_pod 1200
