"""What does designating a source as unreliable cost, and where?

Task 2b ORACLE network; the reliability input is overwritten. Per-item PSNR
change relative to the same network with r = (1, 1), grouped by target
contrast and by the contrast that received the flag.

  clean inputs   flag source 0 / source 1 at r in {0.1, 0.4, 0.7}
                 (v2 measured 0.07 dB with source 0 at r = 0.1; the gating
                 experiment measured 0.23 dB with a random source at 0.4)
  corrupted      flag the truly corrupted source / the other source at
                 r = 0.4 (and the true r), severe intensity corruptions and
                 3-slice misalignment

    python eval_designation.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (CONTRASTS, EVAL_SEED, MISALIGN, Task2EvalDataset,
                  _SliceStore, read_split)
from eval_uncertainty_full import mmean
from reliability import load_checkpoint_model
from train_task2 import autocast

ROOT = Path(__file__).parent


@torch.no_grad()
def run(model, ds, kk, variants, dev, bs, nw):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
    cols, off = {}, 0
    for x, y, target, mask, r in dl:
        n = x.shape[0]
        k = torch.as_tensor(kk[off:off + n], device=dev)
        off += n
        x, y, target = x.to(dev), y.to(dev)[:, 0], target.to(dev)
        r = r.to(dev).float()
        ar = torch.arange(n, device=dev)
        m = mask.to(dev)[:, 0].float() > 0.5
        valid = m.flatten(1).sum(1) >= 100
        mf = m.float()
        vals = {"target": target.float(), "k": k.float()}
        for name, fn in variants.items():
            rr = fn(r, k, ar)
            with autocast(dev):
                p = model(x, target, rr)[0].float()[:, 0]
            vals[name] = 10 * torch.log10(
                64.0 / mmean((p - y) ** 2, mf).clamp(min=1e-12))
        for a, v in vals.items():
            cols.setdefault(a, []).append(v[valid].float().cpu())
    return {a: torch.cat(v).numpy() for a, v in cols.items()}


def flag(src_idx_fn, val):
    def fn(r, k, ar):
        rr = torch.ones_like(r)
        rr[ar, src_idx_fn(k)] = val
        return rr
    return fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", default="nafnet32_task2b_oracle_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True
    ck = torch.load(ROOT / "runs" / args.oracle / "best.pt", map_location=dev)
    model = load_checkpoint_model(ck).to(dev).eval()
    assert model.mode == "oracle"
    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    std = dict(store=store, limit_items=args.limit_items)
    ones = lambda r, k, ar: torch.ones_like(r)  # noqa: E731

    plan = [("clean", "clean", {"ones": ones, **{
        f"s{j}@{v}": flag((lambda j: lambda k: torch.full_like(k, j))(j), v)
        for j in (0, 1) for v in (0.1, 0.4, 0.7)}})]
    corr = {"ones": ones, "true": lambda r, k, ar: r,
            "flag_k@0.4": flag(lambda k: k, 0.4),
            "flag_other@0.4": flag(lambda k: 1 - k, 0.4)}
    plan += [(f"{a}/sev", (a, 1.0), corr)
             for a in ("rician", "motion", "bias", "ghosting")]
    plan.append(("misalign3", (MISALIGN, 1.0), corr))

    out = {"split": args.split, "n_subjects": len(subjects), "conditions": {}}
    for name, cond, variants in plan:
        ds = Task2EvalDataset(condition=cond, **std)
        kk = np.array([int(np.random.default_rng([EVAL_SEED, i, t])
                           .integers(0, 2)) for i, t in ds.items])
        o = run(model, ds, kk, variants, dev, args.batch_size,
                args.num_workers)
        tg = o["target"].astype(int)
        k = o["k"].astype(int)
        res = {"n": int(len(tg)),
               "mean": {v: float(o[v].mean()) for v in variants}}
        # group: (target, flagged contrast) -> mean delta vs ones
        groups = {}
        for v in variants:
            if v in ("ones", "true"):
                continue
            if name == "clean":
                j = np.full_like(k, int(v[1]))
            elif v.startswith("flag_k"):
                j = k
            else:
                j = 1 - k
            src = np.array([[c for c in range(3) if c != t] for t in range(3)])
            fc = src[tg, j]
            d = o[v] - o["ones"]
            for t in range(3):
                for c in range(3):
                    sel = (tg == t) & (fc == c)
                    if sel.any():
                        groups.setdefault(v, {})[
                            f"{CONTRASTS[t]}<-flag {CONTRASTS[c]}"] = \
                            [float(d[sel].mean()), int(sel.sum())]
            res.setdefault("delta_vs_ones", {})[v] = float(d.mean())
        res["by_target_and_flagged_contrast"] = groups
        out["conditions"][name] = res
        print(f"\n{name} (n {res['n']})  [{time.time()-t0:.0f}s]")
        print("  mean PSNR: " + "  ".join(
            f"{v} {res['mean'][v]:.3f}" for v in variants))
        for v, g in groups.items():
            print(f"  {v:15s} delta vs ones {res['delta_vs_ones'][v]:+.3f} | "
                  + "  ".join(f"{key} {dv:+.3f}" for key, (dv, _) in g.items()))
    path = ROOT / "runs" / f"designation_{args.split}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\n-> {path}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
