#!/bin/bash
# After run_seed1_hyb.sh: archive the seed-1 results to the network volume
# and verify the copy, so the pod can be terminated right away. Writes
# nothing unless the chain completed and produced the gate summary.
#
#   setsid nohup bash scripts/finalize_seed1.sh > runs/finalize.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
until grep -q "chain complete" runs/seed1_hyb.log 2>/dev/null; do
  if grep -q "FAILED" runs/seed1_hyb.log 2>/dev/null; then
    echo "[fin] $(date -u +%FT%TZ) chain failed; no archive written"; exit 1
  fi
  sleep 300
done
[ -s runs/hybrid_gate2_seed1.txt ] || { echo "[fin] no gate summary"; exit 1; }
V=/workspace/ccmri_v2
tar cf /root/seed1hyb_v2.tar runs/nafnet32_ctx3_anchor_seed1 \
  runs/ctx_val_hyb_s1.json runs/ctx_val_hyb_s1.npz \
  runs/ctx_test_hyb_s1.json runs/ctx_test_hyb_s1.npz \
  runs/hybrid_gate2_seed1.txt runs/hybrid_gate2_seed1.json runs/seed1_hyb.log \
  configs/nafnet32_ctx3_anchor_seed1.yaml scripts/run_seed1_hyb.sh \
  scripts/fit_reselect_gate.py scripts/finalize_seed1.sh || exit 1
H=$(sha256sum /root/seed1hyb_v2.tar | cut -d' ' -f1)
cp /root/seed1hyb_v2.tar "$V/seed1hyb_v2.tar.part" && mv "$V/seed1hyb_v2.tar.part" "$V/seed1hyb_v2.tar"
H2=$(sha256sum "$V/seed1hyb_v2.tar" | cut -d' ' -f1)
[ "$H" = "$H2" ] || { echo "[fin] copy on the volume does not match"; exit 1; }
cp runs/hybrid_gate2_seed1.txt "$V/hybrid_gate2_seed1.txt"
echo "$H  seed1hyb_v2.tar" >> "$V/SHA256SUMS"
echo "seed1hyb_v2.tar: seed 1 of the 2.5D anchor net (a25) and the hybrid with the stricter gate - checkpoint, val/test JSON + per-item npz, gate fit, logs, scripts (added $(date -u +%F)); summary also in hybrid_gate2_seed1.txt" >> "$V/README.txt"
echo "[fin] $(date -u +%FT%TZ) archived $V/seed1hyb_v2.tar sha256 $H; pod can be terminated"
