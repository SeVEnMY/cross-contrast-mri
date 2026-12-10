"""Counterfactual-reliability evaluation of an ORACLE checkpoint.

Is the oracle's gain on through-plane misalignment "reliability", or only
"being told which source is the anchor"? The inputs stay exactly those of
eval_task2 (same items, same corrupted source); only the reliability
vector fed to the model changes:

- ``true``       the real reliabilities (must reproduce eval_task2)
- ``ones``       (1, 1): the side information is withheld
- ``const<c>``   every corrupted source gets the same value c, whatever
                 its severity: says WHICH source, not HOW bad
- ``swapped``    the two reliabilities exchanged: points at the wrong source
- ``noisy<s>``   true + N(0, s^2) on both entries, clipped to [0, 1]
- ``falsealarm<c>`` (clean inputs only) source 0 is declared unreliable

Writes runs/<run>/eval_rcf_<split>_<mask>.json.

    python eval_r_counterfactual.py --run nafnet32_task2b_oracle_seed0
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from corruptions import LEVELS
from data import MASK_PROTOCOLS, MISALIGN, Task2EvalDataset, _SliceStore, \
    read_split
from reliability import load_checkpoint_model
from train_task2 import evaluate

ROOT = Path(__file__).parent
SPLIT_FILES = {"val": "val.txt", "test": "test.txt"}


class ROverride(nn.Module):
    """Wraps an oracle model and rewrites the reliability it is given."""

    def __init__(self, model, variant, seed=0):
        super().__init__()
        self.model, self.variant = model, variant
        self.mode = model.mode
        self.gen = torch.Generator().manual_seed(seed)

    def forward(self, x, target, r_true=None):
        v, r = self.variant, r_true.clone().float()
        if v == "ones":
            r = torch.ones_like(r)
        elif v.startswith("const"):
            r = torch.where(r < 1.0, torch.full_like(r, float(v[5:])), r)
        elif v == "swapped":
            r = r.flip(1)
        elif v.startswith("noisy"):
            noise = torch.randn(r.shape, generator=self.gen) * float(v[5:])
            r = (r + noise.to(r.device)).clamp(0.0, 1.0)
        elif v.startswith("falsealarm"):
            r[:, 0] = float(v[10:])
        elif v != "true":
            raise ValueError(v)
        pred, _ = self.model(x, target, r)
        return pred, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--split", default="val", choices=list(SPLIT_FILES))
    p.add_argument("--mask", default="head_fov", choices=list(MASK_PROTOCOLS))
    p.add_argument("--limit-subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()

    run_dir = Path(args.runs_dir) / args.run
    ckpt = torch.load(run_dir / args.ckpt, map_location=args.device)
    cfg = ckpt["config"]
    model = load_checkpoint_model(ckpt).to(args.device).eval()
    assert model.mode == "oracle", f"needs an oracle checkpoint, got {model.mode}"
    subjects = read_split(
        ROOT / cfg["data"]["splits_dir"] / SPLIT_FILES[args.split])
    if args.limit_subjects:
        subjects = subjects[:args.limit_subjects]
    store = _SliceStore(ROOT / cfg["data"]["slices_dir"], subjects)

    mis = ["true", "ones", "const0.7", "const0.4", "const0.1", "swapped",
           "noisy0.1", "noisy0.2", "noisy0.3"]
    plan = [(f"{MISALIGN}/{n}", (MISALIGN, s), v)
            for n, s in LEVELS for v in mis]
    plan += [("rician/severe", ("rician", 1.0), v)
             for v in ("true", "ones", "swapped")]
    plan += [("bias/severe", ("bias", 1.0), v)
             for v in ("true", "ones", "swapped")]
    plan += [("clean", "clean", v)
             for v in ("true", "falsealarm0.7", "falsealarm0.1")]

    print(f"r-counterfactual {args.run} (epoch {ckpt['epoch']}) on "
          f"{args.split}: {len(subjects)} subjects, mask {args.mask}")
    results, t0 = {}, time.time()
    for cond_name, cond, variant in plan:
        ds = Task2EvalDataset(store=store, condition=cond, action="keep",
                              limit_items=args.limit_items,
                              mask_protocol=args.mask)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
        r = evaluate(ROverride(model, variant).eval(), dl, args.device)
        results[f"{cond_name}|{variant}"] = r
        print(f"  {cond_name:18s} {variant:14s} psnr {r['psnr_avg']:.3f} "
              f"ssim {r['ssim_avg']:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    out = {"run": args.run, "ckpt": args.ckpt, "epoch": ckpt["epoch"],
           "split": args.split, "mask": args.mask,
           "n_subjects": len(subjects), "results": results}
    out_path = run_dir / f"eval_rcf_{args.split}_{args.mask}.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
