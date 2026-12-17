"""Check: scripts/eval_lsm.py --tiebreak with the original LSM and a25 (a
stride run) reproduces the stored LSM+TB per item (lsm_tiebreak.py).
    python scripts/check_tb.py runs val runs/tbcheck_val
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lsm_tiebreak import TIE, load, tiebreak  # noqa: E402

runs, split, prefix = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
C, J = load(split, runs)
Z = np.load(prefix + ".npz")
bad, n_all, out = 0, 0, []
for n, c in C.items():
    key = n.replace("/", "_")
    if key + "|pos" not in Z.files:
        continue
    pos = Z[key + "|pos"].astype(np.int64)
    o = tiebreak(c, TIE)
    for t in ("good", "bad"):
        so = np.where(o["sw_" + t], 0.0, c["off" + t])[pos]
        no = Z[f"{key}|off_{t}"].astype(float)
        mm = int((so != no).sum())
        bad += mm
        n_all += len(pos)
        d = Z[f"{key}|psnr_lsm_{t}"].astype(float) - o[t][pos]
        out.append(f"{n:13s} {t:4s} n {len(pos):4d} off_mismatch {mm:3d} "
                   f"mean_d {d.mean():+.4f} max_abs_d {np.abs(d).max():.4f}")
print("\n".join(out))
print(f"TOTAL off_mismatch {bad} of {n_all}")
