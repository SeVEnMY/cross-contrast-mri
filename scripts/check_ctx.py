"""Checks for context.py: centre slices identical to the 2D datasets, W=0
identical to the 2D inputs, misaligned windows contain the target slice,
and data-loader throughput.

    python scripts/check_ctx.py [--bench-workers 8,16,24]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context import (ContextEvalDataset, ContextTrainDataset,  # noqa: E402
                     centre_channels)
from data import (MISALIGN, TASK2_ARTIFACTS, Task2EvalDataset,  # noqa: E402
                  _SliceStore, read_split)
from finetune_anchor import AnchorTrainDataset  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--bench-workers", default="8,16,24")
p.add_argument("--bench-batches", type=int, default=60)
args = p.parse_args()
sl = ROOT / "data/slices"
arts = TASK2_ARTIFACTS
cfg = dict(p_clean=0.2, p_drop=0.15, min_severity=0.05, artifacts=arts)

# eval: centre channels == 2D x, for every condition family
val = read_split(ROOT / "splits/val.txt")[:3]
store = _SliceStore(sl, val)
conds = ["clean", "mixed", (MISALIGN, 1 / 3), (MISALIGN, 1.0)] + \
    [(a, 1.0) for a in ("rician", "motion", "bias", "ghosting")]
bad = 0
for cond in conds:
    d2 = Task2EvalDataset(store=store, condition=cond)
    for W in (0, 3):
        dc = ContextEvalDataset(store=store, condition=cond, context=W)
        cc = centre_channels(W)
        for j in range(0, len(d2), max(1, len(d2) // 40)):
            x2, y2, t2, m2, r2 = d2[j]
            xc, yc, tc, mc, rc, k = dc[j]
            ok = (torch.equal(xc[cc], x2) and torch.equal(yc, y2) and t2 == tc
                  and torch.equal(m2, mc) and torch.equal(r2, rc))
            if not ok:
                bad += 1
                print("EVAL MISMATCH", cond, W, j)
print(f"eval centre == 2D: {'OK' if not bad else f'{bad} mismatches'}")

# train: centre channels and code == AnchorTrainDataset
tr = read_split(ROOT / "splits/train.txt")[:4]
a2 = AnchorTrainDataset(sl, tr, seed=0, **cfg)
bad = 0
for W in (0, 3):
    ct = ContextTrainDataset(sl, tr, seed=0, context=W, **cfg)
    for ep in (0, 1):
        a2.set_epoch(ep)
        ct.set_epoch(ep)
        for idx in range(0, len(a2), 3):
            xa, ya, ta, ca = a2[idx]
            xc, yc, tcc, cc_ = ct[idx]
            ok = (torch.equal(xc[centre_channels(W)], xa)
                  and torch.equal(yc, ya) and ta == tcc and torch.equal(ca, cc_))
            if not ok:
                bad += 1
                if bad < 5:
                    print("TRAIN MISMATCH", W, ep, idx)
print(f"train centre/code == AnchorTrainDataset: "
      f"{'OK' if not bad else f'{bad} mismatches'}")

# misaligned window contains the true slice of the shifted source
ds = ContextEvalDataset(store=store, condition=(MISALIGN, 1.0), context=3)
hits = n = 0
for j in range(0, len(ds), 7):
    x, y, t, m, r, k = ds[j]
    i, target = ds.items[j]
    src = [c for c in range(3) if c != target]
    true = torch.from_numpy(store.slice_contrasts(i)[src[k]])
    win = x[k * 7:(k + 1) * 7]
    hits += any(torch.equal(win[d], true) for d in range(7))
    n += 1
print(f"misalign3 window contains the true slice: {hits}/{n}")

# throughput
ct = ContextTrainDataset(sl, read_split(ROOT / "splits/train.txt")[:40],
                         seed=0, context=3, **cfg)
for nw in [int(v) for v in args.bench_workers.split(",")]:
    dl = DataLoader(ct, batch_size=16, shuffle=True, num_workers=nw,
                    drop_last=True)
    it = iter(dl)
    for _ in range(5):
        next(it)
    t0 = time.time()
    for _ in range(args.bench_batches):
        next(it)
    dt = (time.time() - t0) / args.bench_batches
    print(f"W=3 loader, {nw} workers: {dt:.3f} s/batch of 16")
    del it, dl
