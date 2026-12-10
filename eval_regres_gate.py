"""Zero-shot gate: how much does a *registration residual* hurt synthesis?

A source acquired on a different slice grid can be registered and
resampled onto the anchor grid, but what was never sampled at the anchor
position is not recovered: the resampled source is a slab-averaged,
linearly interpolated version of the anatomy. We simulate exactly that on
one source (the same one the Task 2 grid corrupts):

  acquisition  slabs of thickness s (in voxels of the stored grid),
               contiguous, at a random phase relative to the anchor slice
  resampling   linear interpolation between the two nearest slab centres

along either the stored slice axis (``tp``: through-plane, built from
neighbouring slices, invisible inside a single 2D slice) or one in-plane
axis (``ip0`` / ``ip1``: a 1D blur + sub-voxel shift inside the image).

No model was trained on this. The question is only whether there is
anything to gain: if the corruption-augmented blind model loses < ~0.3 dB,
there is no headroom for a reliability / geometry input.

    python eval_regres_gate.py --limit-subjects 20
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (EVAL_SEED, MISALIGN, Task2EvalDataset, _SliceStore,
                  brain_mask, metric_mask, read_split)
from eval_r_counterfactual import ROverride
from reliability import load_checkpoint_model
from train_task2 import evaluate

ROOT = Path(__file__).parent


def resample_kernel(s, a):
    """{offset: weight} of the anchor-position estimate obtained by linear
    interpolation (fraction ``a`` towards the upper slab) between two
    contiguous slabs of thickness ``s``; the lower slab is centred a*s
    below the anchor."""
    w = {}
    for centre, wi in ((-a * s, 1.0 - a), (-a * s + s, a)):
        lo, hi = centre - s / 2.0, centre + s / 2.0
        for z in range(int(np.floor(lo)) - 1, int(np.ceil(hi)) + 2):
            ov = min(hi, z + 0.5) - max(lo, z - 0.5)
            if ov > 1e-9 and wi > 0:
                w[z] = w.get(z, 0.0) + wi * ov / s
    return w


class RegResDataset(Task2EvalDataset):
    """condition = (axis, s) with axis in {"tp", "ip0", "ip1"}."""

    def __getitem__(self, j):
        i, target = self.items[j]
        stack = self.store.slice_contrasts(i)
        src = [c for c in range(3) if c != target]
        x = np.ascontiguousarray(stack[src])
        y = np.ascontiguousarray(stack[target:target + 1])
        mask = metric_mask(stack, target, self.mask_protocol)
        r = np.ones(2, dtype=np.float32)
        k = int(np.random.default_rng([EVAL_SEED, i, target]).integers(0, 2))
        axis, s = self.condition
        a = float(np.random.default_rng(
            [EVAL_SEED, i, target, 977, int(s)]).random())
        out = np.zeros_like(x[k])
        for off, wgt in resample_kernel(s, a).items():
            if axis == "tp":
                nb, o = None, off
                while nb is None:  # clamp at the edge of the stored stack
                    nb = self.store.neighbor(i, src[k], o)
                    o -= int(np.sign(o)) if o else 0
                out += wgt * nb
            else:
                ax = 0 if axis == "ip0" else 1
                pad = [(0, 0), (0, 0)]
                pad[ax] = (abs(off), abs(off))
                p = np.pad(x[k], pad, mode="edge")
                sl = [slice(None), slice(None)]
                n = x[k].shape[ax]
                sl[ax] = slice(abs(off) + off, abs(off) + off + n)
                out += wgt * p[tuple(sl)]
        clean_k = x[k].copy()
        x[k] = out
        r[k] = 0.5  # marks the resampled source for the const<c> variants
        m = brain_mask(clean_k)
        rmse = float(np.sqrt(((out - clean_k) ** 2)[m].mean())) \
            if m.sum() > 500 else float("nan")
        return (torch.from_numpy(x), torch.from_numpy(y), target,
                torch.from_numpy(mask)[None], torch.from_numpy(r),
                torch.tensor(rmse))


class DropLast(torch.utils.data.Dataset):
    """Hides the extra RMSE field from train_task2.evaluate."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, j):
        return self.ds[j][:5]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit-subjects", type=int, default=20)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--task1-runs-dir", default="/workspace/work/runs")
    p.add_argument("--task1-run", default="nafnet32_task1_seed0")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device

    def load(run_dir):
        ck = torch.load(Path(run_dir) / "best.pt", map_location=dev)
        return load_checkpoint_model(ck).to(dev).eval()

    task1 = load(Path(args.task1_runs_dir) / args.task1_run)
    blind = load(ROOT / "runs/nafnet32_task2b_blind_seed0")
    oracle = load(ROOT / "runs/nafnet32_task2b_oracle_seed0")
    models = [("task1", task1), ("blind", blind),
              ("oracle|ones", ROverride(oracle, "ones").eval()),
              ("oracle|c0.7", ROverride(oracle, "const0.7").eval()),
              ("oracle|c0.4", ROverride(oracle, "const0.4").eval()),
              ("oracle|c0.1", ROverride(oracle, "const0.1").eval())]

    subjects = read_split(ROOT / "splits/val.txt")[:args.limit_subjects]
    store = _SliceStore(ROOT / "data/slices", subjects)
    print(f"registration-residual gate: {len(subjects)} val subjects")

    def dl(ds):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers)

    res, t0 = {}, time.time()

    def run(key, ds, which):
        for name, m in which:
            r = evaluate(m, dl(ds), dev)
            res[f"{key}|{name}"] = r
            print(f"  {key:10s} {name:12s} psnr {r['psnr_avg']:.3f} ssim "
                  f"{r['ssim_avg']:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    # references on the same subject subset
    std = dict(store=store, limit_items=args.limit_items)
    run("clean", Task2EvalDataset(condition="clean", **std),
        [models[0], models[1], ("oracle|true", oracle)])
    run("drop", Task2EvalDataset(condition=("rician", 1.0), action="drop",
                                 **std), [models[1], ("oracle|true", oracle)])
    run("misalign1", Task2EvalDataset(condition=(MISALIGN, 1 / 3), **std),
        [models[1], ("oracle|true", oracle)])

    conds = [("tp", 1), ("tp", 2), ("tp", 3), ("tp", 5),
             ("ip0", 3), ("ip0", 5), ("ip1", 3), ("ip1", 5)]
    for axis, s in conds:
        ds = RegResDataset(condition=(axis, s), **std)
        n = len(ds)
        vals = [float(ds[j][5]) for j in range(0, n, max(1, n // 300))]
        rm = float(np.nanmean(vals))
        key = f"{axis}/s{s}"
        res[f"{key}|rmse"] = rm
        print(f"  {key:10s} foreground RMSE vs clean source {rm:.3f}",
              flush=True)
        run(key, DropLast(ds), models)

    out = ROOT / "runs/regres_gate_val.json"
    out.write_text(json.dumps({"n_subjects": len(subjects),
                               "results": res}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
