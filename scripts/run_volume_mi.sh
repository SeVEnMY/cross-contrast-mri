#!/bin/bash
# Volume-level MI baseline (CPU pod with the archive volume): check the archives, extract the
# stored per-item results, run scripts/volume_mi.py, back up once to volume_mi_v2.tar.
#   bash run_volume_mi.sh DIR_WITH_volume_mi.py
set -eo pipefail
S=$(cd "$1" && pwd)
A=/workspace/ccmri_v2
W=/root/vol
mkdir -p $W/runs && cd $W
echo "== machine"; date; python3 --version
python3 -c "import numpy" 2>/dev/null || python3 -m pip install -q numpy 2>/dev/null || (apt-get update -qq && apt-get install -y -qq python3-numpy) > /tmp/apt.log 2>&1
python3 -c "import numpy; print('numpy', numpy.__version__)"
echo "== archive hashes"
(cd $A && grep -E ' (hyb_v2|gate2_v2|lsm_v2|lsm_test_v2|pod2_v2)\.tar$' SHA256SUMS > /tmp/s.txt && sha256sum -c /tmp/s.txt)
tar -xf $A/hyb_v2.tar --wildcards '*ctx_val_hyb.*' '*ctx_test_hyb.*'
tar -xf $A/gate2_v2.tar mi_margin_val.npz mi_margin_test.npz
tar -xf $A/lsm_v2.tar --wildcards '*lsm_val.npz'
tar -xf $A/lsm_test_v2.tar --wildcards '*lsm_test.npz'
find . -path ./runs -prune -o -type f \( -name 'ctx_*_hyb.*' -o -name 'mi_margin_*.npz' -o -name 'lsm_*.npz' \) -print | while read f; do mv "$f" runs/; done
Q=""
for t in slices_v2 pod2_v2 pod1_v2; do
  if [ -z "$Q" ]; then
    tar -xf $A/$t.tar --wildcards '*qc_v2.json' 2>/dev/null || true
    Q=$(find . -name 'qc_v2.json' | head -1)
    echo "qc_v2.json in $t: ${Q:-no}"
  fi
done
ls -la runs
cp "$S/volume_mi.py" . && sha256sum volume_mi.py | cut -c1-16
echo "== run"; date
if [ -n "$Q" ]; then set -- --qc "$Q"; else set --; fi
python3 -I volume_mi.py --runs runs --out runs/volume_mi "$@" > runs/volume_mi.txt 2> runs/volume_mi.err && echo RUN_OK || { echo RUN_FAIL; tail -5 runs/volume_mi.err; exit 1; }
tail -9 runs/volume_mi.txt; date
echo "== backup"
P=/root/pack/volume_mi_v2
if [ ! -f $A/volume_mi_v2.tar ]; then
  mkdir -p $P && cp runs/volume_mi.txt runs/volume_mi.json volume_mi.py $P/
  if [ -n "$Q" ]; then cp "$Q" $P/; fi
  (cd $P && sha256sum * > /tmp/MANIFEST.txt && mv /tmp/MANIFEST.txt $P/)
  tar -cf $A/volume_mi_v2.tar -C /root/pack volume_mi_v2
  cd $A && sha256sum volume_mi_v2.tar >> SHA256SUMS
  echo "volume_mi_v2.tar: volume-level MI re-selection from stored per-item results: text, JSON, script, qc_v2.json, MANIFEST" >> README.txt
fi
cd $A && grep ' volume_mi_v2.tar$' SHA256SUMS > /tmp/s2.txt && sha256sum -c /tmp/s2.txt && echo BACKUP_OK
sha256sum volume_mi_v2.tar $W/runs/volume_mi.txt $W/runs/volume_mi.json | cut -c1-16
