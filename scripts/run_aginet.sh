#!/bin/bash
# AGI-Net as a published baseline (GPU pod with the archive volume): check and extract the
# archives, train the blind AGI-Net on Task 2b with the recipe and seed of the blind NAFNet-32,
# evaluate both on test in the 15 conditions, alone and behind the slice matcher
# (scripts/eval_published.py), back up to aginet_v2.tar, and stop the pod 20 min after the
# backup if nobody has terminated it.
#   setsid nohup bash scripts/run_aginet.sh > /root/aginet.log 2>&1 < /dev/null &
set -o pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
A=/workspace/ccmri_v2
W=/root/aginet
OUT=/root/out
RUN=aginet_task2b_blind_seed0
REF=nafnet32_task2b_blind_seed0
mkdir -p $W/runs $W/data $OUT && cd $W
stamp() { echo "== $1 $(date -u +%H:%M:%SZ)"; }
stop_pod() { cd /; sleep "$1"; runpodctl stop pod "$RUNPOD_POD_ID"; }
fail() { echo "CHAIN_FAIL: $1"; backup; stop_pod 1200; exit 1; }
backup() {
  stamp backup
  local K=/root/pack/aginet_v2
  rm -rf /root/pack; mkdir -p $K/runs $K/scripts $K/configs
  if [ -d runs/$RUN ]; then cp -r runs/$RUN $K/runs/; rm -f $K/runs/$RUN/last.pt.tmp; fi
  for f in runs/published_test.* runs/*.out /root/aginet.log; do if [ -f $f ]; then cp $f $K/runs/; fi; done
  cp published.py models.py data.py train_task2.py $K/; cp scripts/eval_published.py scripts/run_aginet.sh $K/scripts/
  cp configs/$RUN.yaml $K/configs/
  (cd $K && find . -type f | sort | xargs sha256sum > /tmp/M && mv /tmp/M MANIFEST.txt)
  tar -cf $A/aginet_v2.tar.part -C /root/pack aginet_v2 && mv $A/aginet_v2.tar.part $A/aginet_v2.tar
  (cd $A && grep -v ' aginet_v2.tar$' SHA256SUMS > /tmp/S; sha256sum aginet_v2.tar >> /tmp/S; cp /tmp/S SHA256SUMS
   grep -q '^aginet_v2.tar' README.txt || echo "aginet_v2.tar: blind AGI-Net on Task 2b (best.pt, last.pt, train.log, metrics), test evaluation of AGI-Net and the blind NAFNet-32 alone and behind the matcher, code, logs, MANIFEST" >> README.txt
   grep ' aginet_v2.tar$' SHA256SUMS > /tmp/s2 && sha256sum -c /tmp/s2 && echo "$1")
}
( sleep 43200; runpodctl stop pod "$RUNPOD_POD_ID" ) &      # cap: 12 h

stamp machine
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python --version; nproc
echo "MEM $(cat /sys/fs/cgroup/memory.max) CPU $(cat /sys/fs/cgroup/cpu.max)"; df -h /root | tail -1
python -c "import scipy, yaml, PIL" 2>/dev/null || pip install -q scipy pyyaml pillow
python -c "import torch, scipy, yaml, PIL, numpy; print('torch', torch.__version__, torch.cuda.is_available(), 'numpy', numpy.__version__)" || fail imports
Q=$(awk '{ if ($1 == "max") print 0; else print int($1 / $2) }' /sys/fs/cgroup/cpu.max)
NW=$(nproc); if [ "$Q" -gt 0 ] && [ "$Q" -lt "$NW" ]; then NW=$Q; fi
if [ "$NW" -gt 16 ]; then NW=16; fi
echo "loader workers $NW"

stamp "archive hashes"
grep -E ' (slices_v2|pod2_v2|hyb_v2|lsm_test_v2)\.tar$' $A/SHA256SUMS > /tmp/sums
[ "$(wc -l < /tmp/sums)" -eq 4 ] || fail "archives missing in SHA256SUMS"
(cd $A && xargs -P 4 -d '\n' -I{} sh -c 'echo "{}" | sha256sum -c -' < /tmp/sums) || fail hashes
stamp extract
cp $R/*.py $W/ && cp -r $R/scripts $R/configs $R/splits $W/
tar -xf $A/slices_v2.tar -C $W & SL=$!
T=$(mktemp -d)
for f in hyb_v2 lsm_test_v2; do tar -xf $A/$f.tar -C $T; done
tar -xf $A/pod2_v2.tar -C $T --wildcards "*$REF/best.pt"
get() { local n; n=$(find $T -path "*$1" -type f | sort | head -1); [ -n "$n" ] || fail "no $1"; mkdir -p "$(dirname "$2")"; cp "$n" "$2"; }
get ctx_test_hyb.npz runs/ctx_test_hyb.npz; get runs/lsm_test.npz runs/lsm_test.npz
get $REF/best.pt runs/$REF/best.pt
wait $SL || fail slices
ln -sfn slices_v2 data/slices; ls data/slices/ | wc -l
# one flat file per subject, mapped by the loader (the stacks would need about 17 GB of memory)
cat splits/train.txt splits/val.txt splits/test.txt | grep -v '^$' | xargs -P $NW -n 24 \
  python -c "import sys; from data import stack_npy; [stack_npy('data/slices', s) for s in sys.argv[1:]]" || fail npy
ls data/slices/*.npy | wc -l; df -h /root | tail -1

stamp "smoke: 60 steps, one test condition"
python train_task2.py --config configs/$RUN.yaml --run-name smoke --max-steps 60 --limit-val-items 64 --no-lpips \
  --num-workers $NW > runs/smoke_train.out 2>&1 || fail "smoke train: $(tail -2 runs/smoke_train.out | cut -c1-300)"
tail -3 runs/smoke_train.out | cut -c1-300
python scripts/eval_published.py --split test --nets smoke $REF --conditions misalign2 --num-workers $NW \
  --out runs/smoke_eval 2>&1 | tee runs/smoke_eval.out || fail "smoke eval"
python - <<'P' || fail "blind NAFNet-32 does not reproduce the stored PSNR"
import json
c = json.load(open("runs/smoke_eval.json"))["misalign2"]["check_nafnet_blind"]
print("SMOKE_OK" if c < 0.05 else "SMOKE_BAD", c)
assert c < 0.05
P

stamp "train $RUN"
# epochs are compared on every 4th val item (all targets, all subjects) to save time; the blind
# NAFNet-32 used all of them, and its best epoch was the last
python train_task2.py --config configs/$RUN.yaml --num-workers $NW --no-lpips --limit-val-items 3899 > runs/train.out 2>&1 \
  || fail "train: $(tail -2 runs/train.out | cut -c1-300)"
grep -h SUMMARY runs/train.out | cut -c1-300
backup TRAIN_BACKUP_OK

stamp "eval test"
python scripts/eval_published.py --split test --nets $RUN $REF --num-workers $NW --out runs/published_test 2>&1 \
  | tee runs/eval_published.out || fail eval
grep -q PUBLISHED_EVAL_OK runs/eval_published.out || fail "eval incomplete"
backup BACKUP_OK
cp runs/published_test.json runs/eval_published.out runs/$RUN/train.log $OUT/; sha256sum $OUT/*
stamp ALL_DONE
stop_pod 1200
