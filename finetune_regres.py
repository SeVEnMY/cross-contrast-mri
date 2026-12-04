"""Decisive probe for "geometry metadata as a reliability input".

Fine-tunes an existing Task 2b checkpoint for a few epochs on the Task 2b
mixture plus the registration-residual corruption of eval_regres_gate.py
(slab of thickness s voxels at a random phase, linearly interpolated back
to the anchor position; through-plane or in-plane), then evaluates.

  --init blind    no side information (what augmentation alone buys)
  --init oracle   the two reliability maps carry the known geometry:
                  r = 1 - 0.9 * s / 5 for the resampled source. This is
                  NOT oracle knowledge of image quality: s follows from
                  the slice thickness / registration transform, which a
                  real pipeline has.

oracle-ft minus blind-ft on the residual conditions is the value of the
metadata. Evaluation items and phases are those of eval_regres_gate.py
(same subjects with --eval-subjects 20), so the zero-shot numbers there
are the "before" column.

    python finetune_regres.py --init blind  --run-name nafnet32_regresft_blind_seed0
    python finetune_regres.py --init oracle --run-name nafnet32_regresft_meta_seed0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from corruptions import reliability_from_severity
from data import (MISALIGN, Task2EvalDataset, Task2TrainDataset, _SliceStore,
                  read_split)
from eval_r_counterfactual import ROverride
from eval_regres_gate import RegResDataset, resample_kernel
from metrics import ssim_loss
from reliability import load_checkpoint_model
from train_task2 import autocast, evaluate

ROOT = Path(__file__).parent
S_MAX = 5.0
AXES = ("tp", "ip0", "ip1")


def regres_reliability(s):
    return reliability_from_severity(min(1.0, s / S_MAX))


def regres_source(store, idx, contrast, base, axis, s, a, flipped=False):
    """``base`` (H, W) resampled as if acquired in slabs of thickness s."""
    out = np.zeros_like(base)
    for off, wgt in resample_kernel(s, a).items():
        if axis == "tp":
            nb, o = None, off
            while nb is None:
                nb = store.neighbor(idx, contrast, o)
                o -= int(np.sign(o)) if o else 0
            out += wgt * (nb[:, ::-1] if flipped else nb)
        else:
            ax = 0 if axis == "ip0" else 1
            pad = [(0, 0), (0, 0)]
            pad[ax] = (abs(off), abs(off))
            p = np.pad(base, pad, mode="edge")
            sl = [slice(None), slice(None)]
            sl[ax] = slice(abs(off) + off, abs(off) + off + base.shape[ax])
            out += wgt * p[tuple(sl)]
    return out


class RegResTrainDataset(Task2TrainDataset):
    """Task 2b sampling; with probability ``p_regres`` the item instead has
    one source replaced by its registration-residual version."""

    p_regres = 0.5

    def __getitem__(self, idx):
        g = np.random.default_rng([self.seed, self.epoch, idx, 4242])
        if g.random() >= self.p_regres:
            return super().__getitem__(idx)
        stack = self.store.slice_contrasts(idx)
        target = int(g.integers(0, 3))
        flipped = g.random() < 0.5
        if flipped:
            stack = stack[:, :, ::-1]
        src = [c for c in range(3) if c != target]
        x = np.ascontiguousarray(stack[src])
        y = np.ascontiguousarray(stack[target:target + 1])
        r = np.ones(2, dtype=np.float32)
        k = int(g.integers(0, 2))
        axis = AXES[int(g.integers(0, 3))]
        s = float(g.uniform(1.0, S_MAX))
        x[k] = regres_source(self.store, idx, src[k], x[k].copy(), axis, s,
                             float(g.random()), flipped)
        r[k] = regres_reliability(s)
        return (torch.from_numpy(x), torch.from_numpy(y), target,
                torch.from_numpy(r))


class RegResEval(RegResDataset):
    """eval_regres_gate items, with the metadata-derived reliability."""

    def __getitem__(self, j):
        x, y, target, mask, r, _ = super().__getitem__(j)
        rel = float(regres_reliability(self.condition[1]))
        r = torch.where(r < 1.0, torch.full_like(r, rel), r)
        return x, y, target, mask, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, choices=["blind", "oracle"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=0,
                   help="seed of the Task 2b run to start from; also seeds "
                        "this fine-tune (0 reproduces the original run)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--eval-subjects", type=int, default=20)
    p.add_argument("--eval-limit-items", type=int, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    src_run = ROOT / "runs" / f"nafnet32_task2b_{args.init}_seed{args.seed}"
    ckpt = torch.load(src_run / "best.pt", map_location=dev)
    cfg, t2 = ckpt["config"], ckpt["config"]["task2"]
    model = load_checkpoint_model(ckpt).to(dev)
    run_dir = ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(run_dir / "train.log", "a") as f:
            f.write(line + "\n")

    train_subjects = read_split(ROOT / "splits/train.txt")
    if args.limit_train_subjects:
        train_subjects = train_subjects[:args.limit_train_subjects]
    ds = RegResTrainDataset(ROOT / "data/slices", train_subjects,
                            seed=1 + 100 * args.seed,
                            p_clean=t2["p_clean"], p_drop=t2["p_drop"],
                            min_severity=t2["min_severity"],
                            artifacts=tuple(t2["artifacts"]))
    steps_per_epoch = len(ds) // args.batch_size
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.999), weight_decay=1e-4)
    warm = min(200, total // 4 + 1)

    def lr_at(st):
        if st < warm:
            return (st + 1) / warm
        q = (st - warm) / max(1, total - warm)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log(f"fine-tune {args.run_name} from {src_run.name} (epoch "
        f"{ckpt['epoch']}, mode {model.mode}): {len(train_subjects)} train "
        f"subjects, {total} steps, lr {args.lr}")

    step, t0, done = 0, time.time(), False
    for epoch in range(args.epochs):
        if done:
            break
        ds.set_epoch(epoch)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True,
                            drop_last=True,
                            generator=torch.Generator().manual_seed(epoch))
        model.train()
        run_l1 = run_n = 0
        for x, y, target, r in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            target, r = target.to(dev), r.to(dev)
            with autocast(dev):
                pred, _ = model(x, target, r)
                l1 = F.l1_loss(pred.float(), y)
                loss = l1 + ssim_loss(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_l1 += l1.item()
            run_n += 1
            step += 1
            if step % 100 == 0 or step <= 3:
                log(f"epoch {epoch} step {step}/{total} l1 {run_l1/run_n:.4f}"
                    f" lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time()-t0)/step:.3f}s/step")
            if step >= total:
                done = True
                break
    torch.save({"model": model.state_dict(), "epoch": ckpt["epoch"],
                "step": step, "config": cfg,
                "finetuned_from": src_run.name}, run_dir / "best.pt")
    log(f"training done in {(time.time()-t0)/60:.1f} min -> best.pt")

    model.eval()
    subjects = read_split(ROOT / "splits/val.txt")[:args.eval_subjects]
    store = _SliceStore(ROOT / "data/slices", subjects)
    std = dict(store=store, limit_items=args.eval_limit_items)

    def dl(d):
        return DataLoader(d, batch_size=32, shuffle=False,
                          num_workers=args.num_workers)

    res, t1 = {}, time.time()

    def run(key, d, variants=("true",)):
        for v in variants:
            m = model if v == "true" else ROverride(model, v).eval()
            out = evaluate(m, dl(d), dev)
            res[f"{key}|{v}"] = out
            log(f"  {key:12s} {v:6s} psnr {out['psnr_avg']:.3f} ssim "
                f"{out['ssim_avg']:.4f}  [{time.time()-t1:.0f}s]")

    extra = ("true", "ones") if model.mode == "oracle" else ("true",)
    run("clean", Task2EvalDataset(condition="clean", **std))
    run("drop", Task2EvalDataset(condition=("rician", 1.0), action="drop",
                                 **std))
    run("mixed5", Task2EvalDataset(condition="mixed",
                                   artifacts=tuple(t2["artifacts"]), **std))
    run("misalign3", Task2EvalDataset(condition=(MISALIGN, 1.0), **std))
    for axis in AXES:
        for s in (1, 2, 3, 5):
            run(f"{axis}/s{s}", RegResEval(condition=(axis, s), **std), extra)
    (run_dir / "eval_regres_ft.json").write_text(json.dumps(
        {"run": args.run_name, "init": src_run.name,
         "n_subjects": len(subjects), "steps": step, "results": res},
        indent=1))
    log(f"SUMMARY {args.run_name} done -> eval_regres_ft.json")


if __name__ == "__main__":
    main()
