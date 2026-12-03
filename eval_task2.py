"""Task 2 severity-grid evaluation of one checkpoint.

Conditions (every slice x every target of the split, identical corruption
draws for every model — see data.Task2EvalDataset):

- ``clean``                      both sources clean
- ``<artifact>/<level>/keep``    one source corrupted, fed to the model
                                 (4 image artifacts + through-plane
                                 misalignment, x mild / moderate / severe)
- ``drop``                       the same source discarded (zero-filled,
                                 reliability 0) — independent of artifact

keep vs drop per level is the discard-threshold analysis: where the keep
curve falls below the drop line, the corrupted source hurts more than it
helps. Works for Task 2 checkpoints (blind / oracle / inferred) and for
Task 1 baselines (keep conditions only: they were never trained with a
dropped source). Writes runs/<run>/eval_task2_<split>.json.

Usage:
    python eval_task2.py --run nafnet32_task2_inferred_seed0
    python eval_task2.py --run unet_task1_seed0            # Task 1 reference
    python eval_task2.py --run ... --split test            # final numbers only
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from corruptions import ARTIFACTS, LEVELS
from data import (MASK_PROTOCOLS, TASK2_ARTIFACTS, Task2EvalDataset,
                  _SliceStore, read_split)
from metrics import LPIPSScorer
from reliability import Task1Adapter, load_checkpoint_model
from train_task2 import evaluate

ROOT = Path(__file__).parent
SPLIT_FILES = {"val": "val.txt", "test": "test.txt",
               "heldout": "test_heldout_site_IOP.txt"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name under runs/")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"),
                   help="where the run folder lives (e.g. the Task 1 tree)")
    p.add_argument("--data-root", default=str(ROOT),
                   help="root that the checkpoint's data paths are relative to")
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--split", default="val", choices=list(SPLIT_FILES))
    p.add_argument("--limit-subjects", type=int, default=None)
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lpips-subjects", type=int, default=0,
                   help="also report LPIPS on the first N subjects (0 = off)")
    p.add_argument("--mask", default="head_fov", choices=list(MASK_PROTOCOLS),
                   help="metric mask protocol (data.metric_mask)")
    p.add_argument("--only-clean", action="store_true",
                   help="clean inputs only, e.g. to re-score a Task 1 "
                        "baseline under another mask protocol")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()

    run_dir = Path(args.runs_dir) / args.run
    ckpt = torch.load(run_dir / args.ckpt, map_location=args.device)
    cfg = ckpt["config"]
    model = load_checkpoint_model(ckpt).to(args.device).eval()
    is_task1 = isinstance(model, Task1Adapter)
    subjects = read_split(
        ROOT / cfg["data"]["splits_dir"] / SPLIT_FILES[args.split])
    if args.limit_subjects:
        subjects = subjects[:args.limit_subjects]
    slices_dir = Path(args.data_root) / cfg["data"]["slices_dir"]
    store = _SliceStore(slices_dir, subjects)
    lp_store = _SliceStore(slices_dir, subjects[:args.lpips_subjects]) \
        if args.lpips_subjects else None
    scorer = LPIPSScorer(args.device) if lp_store else None
    print(f"eval {args.run} ({args.ckpt}, epoch {ckpt['epoch']}, mode "
          f"{model.mode}) on {args.split}: {len(subjects)} subjects, "
          f"mask {args.mask}")

    conditions = [("clean", "clean", "keep")]
    if args.only_clean:
        pass
    elif not is_task1:
        conditions.append(("drop", (ARTIFACTS[0], 1.0), "drop"))
    for art in TASK2_ARTIFACTS if not args.only_clean else ():
        for name, sev in LEVELS:
            conditions.append((f"{art}/{name}/keep", (art, sev), "keep"))

    def loader(st, cond, action, limit=None):
        ds = Task2EvalDataset(store=st, condition=cond, action=action,
                              limit_items=limit, mask_protocol=args.mask)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers)

    results, t0 = {}, time.time()
    for key, cond, action in conditions:
        results[key] = evaluate(
            model, loader(store, cond, action, args.limit_items), args.device,
            scorer, loader(lp_store, cond, action) if lp_store else None)
        r = results[key]
        print(f"  {key:24s} psnr {r['psnr_avg']:.3f} ssim {r['ssim_avg']:.4f}"
              + "".join(f" {c} {r[f'psnr_{c}']:.2f}" for c in ("t1", "t2", "pd")
                        if f"psnr_{c}" in r)
              + (f" lpips {r['lpips_avg']:.4f}" if "lpips_avg" in r else "")
              + (f" r_mae {r['r_mae']:.4f}" if "r_mae" in r else "")
              + f"  [{time.time()-t0:.0f}s]", flush=True)

    out = {"run": args.run, "ckpt": args.ckpt, "epoch": ckpt["epoch"],
           "mode": model.mode, "split": args.split, "mask": args.mask,
           "n_subjects": len(subjects), "levels": dict(LEVELS),
           "results": results}
    out_path = run_dir / (f"eval_task2_{args.split}_{args.mask}"
                          + ("_clean" if args.only_clean else "") + ".json")
    out_path.write_text(json.dumps(out, indent=1))

    if not args.only_clean:
        print("\nPSNR (avg over targets):  clean "
              f"{results['clean']['psnr_avg']:.2f}"
              + (f"   drop {results['drop']['psnr_avg']:.2f}"
                 if "drop" in results else ""))
        print(f"  {'artifact':9s} " + " ".join(f"{n:>9s}" for n, _ in LEVELS))
        for art in TASK2_ARTIFACTS:
            print(f"  {art:9s} " + " ".join(
                f"{results[f'{art}/{n}/keep']['psnr_avg']:9.2f}"
                for n, _ in LEVELS))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
