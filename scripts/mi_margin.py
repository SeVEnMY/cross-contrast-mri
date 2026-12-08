"""Per-item NMI scores of the hybrid's MI slice re-selection (CPU, no networks).

eval_ctx.py --hybrid saves per-item PSNRs of a25 and of the hybrid (a25h) for
both anchors, the LOSO score and the good-anchor MI pick, but not the NMI
scores behind the picks. A gate on MI confidence needs them, and only them,
so this script rebuilds exactly the items of that run (same conditions,
ContextEvalDataset(context=6, seed_context=3), same validity rule) and
computes, for each item and each anchor (good: anchor = 1 - k, bad:
anchor = k), the NMI of the other source's 2*Wmi+1 candidate slices with the
anchor's centre slice (the formula of eval_ctx.nmi_pick, on CPU). The work
runs in the DataLoader workers, so it scales with the CPU count.

Check: argmax(nmi_good) - Wmi must equal the run's saved mi_pick
(scripts/fit_reselect_gate.py reports the agreement).

    python scripts/mi_margin.py --split val --num-workers 15
    python scripts/mi_margin.py --split test --num-workers 15
    python scripts/mi_margin.py --split val --subjects 2 --conditions \
        clean,misalign1 --out runs/mi_margin_smoke.npz      # smoke test
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from context import FRAC, ContextEvalDataset  # noqa: E402
from data import MISALIGN, _SliceStore, read_split  # noqa: E402


def src_mask(x, margin=0.3):
    """Copy of eval_uncertainty_full.src_mask (imported there with the
    model modules, which this CPU script does not need)."""
    c = torch.cat([x[..., :8, :8].flatten(2), x[..., :8, -8:].flatten(2),
                   x[..., -8:, :8].flatten(2), x[..., -8:, -8:].flatten(2)],
                  dim=2)
    bg = c.median(dim=2).values
    return (x > bg[..., None, None] + margin).any(dim=1)


def nmi_scores(ref, cands, nb=32):
    """eval_ctx.nmi_pick without the argmax: (B, C) normalised mutual
    information (H(a)+H(b))/H(a,b) of each candidate with ``ref`` (B, H, W)
    over ``ref``'s foreground."""
    B, C = cands.shape[:2]
    fg = src_mask(ref[:, None]).flatten(1).float()            # (B, P)

    def quant(v):
        f = v.flatten(-2)
        lo, hi = f.amin(-1, keepdim=True), f.amax(-1, keepdim=True)
        return ((f - lo) / (hi - lo + 1e-6) * (nb - 1)).round().long() \
            .clamp(0, nb - 1)

    idx = quant(ref)[:, None, :] * nb + quant(cands)          # (B, C, P)
    w = fg[:, None, :].expand(B, C, fg.shape[1]).contiguous()
    joint = torch.zeros(B, C, nb * nb, device=ref.device)
    joint.scatter_add_(2, idx, w)
    p = joint.view(B, C, nb, nb)
    p = p / p.sum((-1, -2), keepdim=True).clamp(min=1)

    def ent(q, dims):
        return -(q * torch.log(q.clamp(min=1e-12))).sum(dims)

    return (ent(p.sum(-1), -1) + ent(p.sum(-2), -1)) / \
        ent(p, (-1, -2)).clamp(min=1e-6)


class Scores(Dataset):
    """Wraps the eval dataset; returns the per-anchor NMI vectors instead
    of the images."""

    def __init__(self, ds, W, Wmi):
        self.ds, self.W, self.Wmi = ds, W, Wmi

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, j):
        W, Wmi = self.W, self.Wmi
        x, y, target, mask, r, k, shift = self.ds[j]
        n_w = 2 * W + 1
        xs = x.float()
        valid = bool((mask[0].float() > 0.5).sum() >= 100)
        out = []
        for anc in (1 - k, k):
            other = 1 - anc
            ref = xs[anc * n_w + W][None]
            cands = torch.stack([xs[other * n_w + W + d]
                                 for d in range(-Wmi, Wmi + 1)], 0)[None]
            out.append(nmi_scores(ref, cands)[0])
        return out[0], out[1], valid, int(k), float(shift), int(target)


def _one_thread(_):
    torch.set_num_threads(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--conditions", default=None)
    p.add_argument("--W", type=int, default=6)
    p.add_argument("--Wmi", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=15)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.set_num_threads(1)
    W, Wmi = args.W, args.Wmi
    out = Path(args.out) if args.out else \
        ROOT / "runs" / f"mi_margin_{args.split}.npz"

    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    # same conditions and names as eval_ctx.py
    conds = [("clean", "clean")]
    conds += [(f"misalign{l}", (MISALIGN, s))
              for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    conds += [(f"{a}/sev", (a, 1.0))
              for a in ("rician", "motion", "bias", "ghosting")]
    conds += [(f"{a}/mod", (a, 2 / 3))
              for a in ("rician", "motion", "bias", "ghosting")]
    conds += [(f"misalign_f{int(o * 10):02d}", (FRAC, o))
              for o in (0.5, 1.5, 2.5)]
    if args.conditions:
        keep = set(args.conditions.split(","))
        conds = [c for c in conds if c[0] in keep]
    print(f"mi_margin ({args.split}, {len(subjects)} subjects, W={W}, "
          f"Wmi={Wmi}, workers {args.num_workers}), store "
          f"{time.time()-t0:.0f}s", flush=True)

    npz = {"W": np.array(W), "Wmi": np.array(Wmi)}
    for name, cond in conds:
        ds = ContextEvalDataset(store=store, condition=cond, context=W,
                                return_shift=True, seed_context=Wmi)
        subj_all = np.array([store.index[i][0] for i, _ in ds.items])
        dl = DataLoader(Scores(ds, W, Wmi), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers,
                        worker_init_fn=_one_thread)
        cols = {a: [] for a in ("nmi_good", "nmi_bad", "valid", "k",
                                "shift", "target")}
        for ng, nb, valid, k, shift, target in dl:
            for a, v in zip(cols, (ng, nb, valid, k, shift, target)):
                cols[a].append(v.numpy())
        o = {a: np.concatenate(v) for a, v in cols.items()}
        valid = o.pop("valid").astype(bool)
        o = {a: v[valid] for a, v in o.items()}
        o["subj"] = subj_all[valid]
        key = name.replace("/", "_")
        for a, v in o.items():
            npz[f"{key}|{a}"] = v
        pick = o["nmi_good"].argmax(1) - Wmi
        print(f"  {name:13s} n {valid.sum():6d} pick!=0 "
              f"{(pick != 0).mean():.3f}  [{time.time()-t0:.0f}s]",
              flush=True)
        np.savez_compressed(out, **npz)
    print(f"-> {out}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
