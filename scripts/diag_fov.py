"""Diagnostic: how much of the Task 1 metric mask lies OUTSIDE the field of
view of the source contrasts, and what that does to the numbers.

Background (seen in the Task 2 smoke sample grids, 2026-12-01): slices are
sagittal, the metric mask (data.brain_mask: target > background + 0.3) is a
head-foreground mask (scalp, face, neck included), and T2/PD cover a
smaller slab than T1 after resampling to the T1 grid. With T1 as target,
part of the mask therefore has no source signal at all.

For each target contrast this prints, over a val subset:
  - share of mask pixels outside the sources' common support
    (support of a contrast in a slice = bounding box of its foreground)
  - masked PSNR over the full mask (the current protocol), over the part
    inside the common support, and over the part outside it.

CPU is enough (U-Net):
    python scripts/diag_fov.py --ckpt /workspace/work/runs/unet_task1_seed0/best.pt \
        --slices-dir /workspace/work/data/slices
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import CONTRASTS, brain_mask, read_split  # noqa: E402
from models import build_model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--slices-dir", default=str(ROOT / "data" / "slices"))
p.add_argument("--subjects", type=int, default=6)
p.add_argument("--stride", type=int, default=3, help="use every n-th slice")
p.add_argument("--device", default="cpu")
a = p.parse_args()

ckpt = torch.load(a.ckpt, map_location=a.device)
model = build_model(ckpt["config"]["model"]).to(a.device).eval()
model.load_state_dict(ckpt["model"])
print(f"model {ckpt['config']['model']} epoch {ckpt['epoch']} from {a.ckpt}")


def support(slice_z):
    fg = brain_mask(slice_z)
    out = np.zeros_like(fg)
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    if len(rows):
        out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
    return out


def psnr(err2, m):
    return 10 * np.log10(64.0 / max(err2[m].mean(), 1e-12))


acc = {t: {"frac": [], "full": [], "in": [], "out": []} for t in range(3)}
subjects = read_split(ROOT / "splits" / "val.txt")[:a.subjects]
for sid in subjects:
    with np.load(f"{a.slices_dir}/{sid}.npz") as d:
        stack = np.stack([d[c] for c in CONTRASTS]).astype(np.float32)
    for i in range(0, stack.shape[1], a.stride):
        s = stack[:, i]
        for t in range(3):
            src = [c for c in range(3) if c != t]
            mask = brain_mask(s[t])
            if mask.sum() < 500:
                continue
            sup = support(s[src[0]]) & support(s[src[1]])
            with torch.no_grad():
                pred = model(torch.from_numpy(s[src])[None].to(a.device))
            err2 = (pred[0, 0].float().cpu().numpy() - s[t]) ** 2
            m_in, m_out = mask & sup, mask & ~sup
            acc[t]["frac"].append(m_out.sum() / mask.sum())
            acc[t]["full"].append(psnr(err2, mask))
            if m_in.sum() >= 500:
                acc[t]["in"].append(psnr(err2, m_in))
            if m_out.sum() >= 500:
                acc[t]["out"].append(psnr(err2, m_out))

print(f"{len(subjects)} val subjects, every {a.stride}-th slice")
print(f"{'target':6s} {'items':>6s} {'mask outside src FOV':>21s} "
      f"{'PSNR full':>10s} {'PSNR inside':>12s} {'PSNR outside':>13s}")
for t in range(3):
    r = acc[t]
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    print(f"{CONTRASTS[t]:6s} {len(r['full']):6d} {100*mean(r['frac']):20.1f}% "
          f"{mean(r['full']):10.2f} {mean(r['in']):12.2f} {mean(r['out']):13.2f}"
          f"  (outside measured on {len(r['out'])} items)")
