"""Checks for --frac-prob (EXPERIMENT_LOG 16e): with frac_prob 0 the new
E2ETrainDataset gives the same samples as the integer-only version used for
arms A and B; with frac_prob 1 every misaligned sample has a non-integer
shift.
    python scripts/check_frac.py old/finetune_e2e_old.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from data import MISALIGN, read_split  # noqa: E402
import finetune_e2e as new  # noqa: E402

spec = importlib.util.spec_from_file_location("fe_old", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ck = torch.load(ROOT / "runs/nafnet32_ctx3_anchor_seed0/best.pt",
                map_location="cpu")
cfg = ck["config"]
t2 = cfg["task2"]
subjects = read_split(ROOT / cfg["data"]["splits_dir"] / "train.txt")[:8]
kw = dict(seed=0, p_clean=t2["p_clean"], p_drop=t2["p_drop"],
          min_severity=t2["min_severity"], artifacts=tuple(t2["artifacts"]),
          context=new.W)
ds_old = old.E2ETrainDataset(ROOT / cfg["data"]["slices_dir"], subjects, **kw)
ds_new = new.E2ETrainDataset(ROOT / cfg["data"]["slices_dir"], subjects, **kw)
for d in (ds_old, ds_new):
    d.set_epoch(new.EPOCH0)
same = 0
for i in range(64):
    a, b = ds_old[i], ds_new[i]
    ok = all(torch.equal(p, q) if torch.is_tensor(p) else p == q
             for p, q in zip(a, b))
    same += int(ok)
print(f"frac_prob 0: {same} of 64 samples identical to the integer-only "
      "dataset")
ds_new.frac_prob = 1.0
n_mis, n_frac, shifts = 0, 0, []
for i in range(len(ds_new)):
    ds_new[i]
    art, shift = ds_new._last
    if art == MISALIGN:
        n_mis += 1
        n_frac += int(abs(shift - round(shift)) > 1e-9)
        shifts.append(abs(shift))
    if n_mis >= 200:
        break
print(f"frac_prob 1: {n_frac} of {n_mis} misaligned samples non-integer; "
      f"|shift| min {min(shifts):.3f} median {np.median(shifts):.3f} "
      f"max {max(shifts):.3f}")
print("CHECK_FRAC_OK" if same == 64 and n_frac == n_mis > 0 else
      "CHECK_FRAC_FAIL")
