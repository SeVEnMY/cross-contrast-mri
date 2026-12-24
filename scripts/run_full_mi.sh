#!/bin/bash
# Full-series MI tables, block scenes, LSM breakdown and the example's LSM scores (CPU pod
# with the archive volume): check, extract, run, back up once to full_mi_v2.tar.
#   bash run_full_mi.sh REPO_DIR
set -eo pipefail
R=$(cd "$1" && pwd)
A=/workspace/ccmri_v2
W=/root/full
mkdir -p $W/runs $W/splits && cd $W
echo "== machine"; date; python3 --version; nproc
(apt-get update -qq && apt-get install -y -qq python3-numpy python3-scipy python3-pip) > /tmp/apt.log 2>&1
python3 -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
echo "== archive hashes"
(cd $A && grep -E ' (hyb_v2|gate2_v2|lsm_v2|lsm_test_v2)\.tar$' SHA256SUMS > /tmp/s.txt && sha256sum -c /tmp/s.txt)
tar -xf $A/hyb_v2.tar --wildcards '*ctx_val_hyb.*' '*ctx_test_hyb.*'
tar -xf $A/gate2_v2.tar mi_margin_val.npz mi_margin_test.npz
tar -xf $A/lsm_v2.tar --wildcards '*lsm_val.npz' '*lsm_seed0/last.pt'
tar -xf $A/lsm_test_v2.tar --wildcards '*lsm_test.npz'
find . -path ./runs -prune -o -type f \( -name 'ctx_*_hyb.*' -o -name 'mi_margin_*.npz' -o -name 'lsm_*.npz' \) -print | while read f; do mv "$f" runs/; done
cp $R/splits/val.txt $R/splits/test.txt splits/
CK=$(find . -name last.pt | head -1); sha256sum $CK | cut -c1-16
ls runs
echo "== full-series MI"; date
python3 $R/scripts/full_mi.py --runs runs --tar $A/slices_v2.tar --splits splits --example $R/results/v2/examples/examples.json --out runs/full_mi > runs/full_mi.txt 2> runs/full_mi.err && echo RUN_OK || { echo RUN_FAIL; tail -5 runs/full_mi.err; }
cat runs/full_mi.err; tail -4 runs/full_mi.txt; date
echo "== example"
python3 -m pip install -q "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu > /tmp/pip.log 2>&1 || python3 -m pip install -q torch > /tmp/pip.log 2>&1 || tail -3 /tmp/pip.log
python3 $R/scripts/lsm_example.py --ckpt $CK --tar $A/slices_v2.tar --example $R/results/v2/examples/examples.json --out runs/lsm_example.json 2>&1 | tail -3 | cut -c1-300
echo "== backup"
P=/root/pack/full_mi_v2
if [ ! -f $A/full_mi_v2.tar ] && grep -q FULL_MI_OK runs/full_mi.txt; then
  mkdir -p $P && cp runs/full_mi.txt runs/full_mi.json runs/full_tables_val.npz runs/full_tables_test.npz $R/scripts/full_mi.py $R/scripts/lsm_example.py $P/
  cp runs/lsm_example.json $P/ || true
  (cd $P && sha256sum * > /tmp/M && mv /tmp/M MANIFEST.txt)
  tar -cf $A/full_mi_v2.tar -C /root/pack full_mi_v2
  cd $A && sha256sum full_mi_v2.tar >> SHA256SUMS
  echo "full_mi_v2.tar: NMI tables of every val/test slice (6 contrast pairs, offsets -6..6 by 0.5), pooled-MI and block results, LSM breakdown, example scores, scripts, MANIFEST" >> README.txt
fi
cd $A && grep ' full_mi_v2.tar$' SHA256SUMS > /tmp/s2.txt && sha256sum -c /tmp/s2.txt && echo BACKUP_OK; ls -la full_mi_v2.tar
mkdir -p /root/out && cp $W/runs/full_mi.txt $W/runs/full_mi.json $W/runs/lsm_example.json /root/out/; sha256sum /root/out/*; date; echo ALL_DONE
