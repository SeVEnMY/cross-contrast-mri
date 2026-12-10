"""Probe: can the synthesis model tell where it should not be trusted?

Adds a per-pixel Laplace scale output b(x) = exp(s(x)) to a fine-tuned
checkpoint (finetune_regres.py) and trains for a few more epochs on the
same mixture (Task 2b families + registration residual):

    loss = L1(mu, y) + (1 - SSIM(mu, y)) + lam * mean(|y - sg(mu)| / b + log b)

The mean is detached inside the likelihood term, so the image objective is
the one used all along; the scale head (two 3x3 convs on the backbone's
last feature map) only has to predict the size of the error.

  --init blind   no side information
  --init meta    reliability inputs as in finetune_regres.py / Task 2b

Evaluation (same 20 val subjects as the gate), per condition:
  psnr            synthesis quality (should not move)
  err, b          mean |error| and mean predicted scale inside the mask
                  (a calibrated Laplace has b = E|error|)
  pix_r           per-image Pearson r between b and |error| over mask pixels
  img_r           across images: r between mean b and mean |error|
  top10           share of the total |error| in the 10% most uncertain px
  detect          P(mean b of the corrupted item > mean b of the same item
                  clean) - 0.5 is chance

    python finetune_uncertainty.py --init blind --run-name nafnet32_unc_blind_seed0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import MISALIGN, Task2EvalDataset, _SliceStore, read_split
from finetune_regres import RegResEval, RegResTrainDataset
from metrics import masked_psnr, ssim_loss
from reliability import load_checkpoint_model
from train_task2 import autocast

ROOT = Path(__file__).parent
INIT = {"blind": "nafnet32_regresft_blind_seed{}",
        "meta": "nafnet32_regresft_meta_seed{}"}


class UncNet(nn.Module):
    def __init__(self, base, width=32):
        super().__init__()
        self.base = base
        self.mode = base.mode
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1),
                                  nn.SiLU(),
                                  nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.head[2].weight)
        nn.init.constant_(self.head[2].bias, math.log(0.1))
        self._feat = None
        base.backbone.ending.register_forward_hook(self._grab)

    def _grab(self, module, inputs, output):
        self._feat = inputs[0]

    def forward(self, x, target, r=None):
        pred, _ = self.base(x, target, r)
        s = self.head(self._feat.float()).clamp(-7.0, 3.0)
        return pred, s


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


@torch.no_grad()
def eval_condition(model, loader, dev, r_ones=False):
    psnr, err, sc, pix_r, top10 = [], [], [], [], []
    for x, y, target, mask, r in loader:
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        r = torch.ones_like(r) if r_ones else r
        with autocast(dev):
            pred, s = model(x, target.to(dev), r.to(dev))
        pred, b = pred.float(), s.float().exp()
        e = (pred - y).abs()
        ps = masked_psnr(pred, y, mask)
        for i in range(x.shape[0]):
            m = mask[i, 0] > 0.5
            if int(m.sum()) < 100:
                continue
            ei, bi = e[i, 0][m], b[i, 0][m]
            psnr.append(float(ps[i]))
            err.append(float(ei.mean()))
            sc.append(float(bi.mean()))
            ec, bc = ei - ei.mean(), bi - bi.mean()
            den = float((ec.pow(2).sum() * bc.pow(2).sum()).sqrt())
            pix_r.append(float((ec * bc).sum()) / den if den > 0 else 0.0)
            k = max(1, int(0.1 * ei.numel()))
            idx = torch.topk(bi, k).indices
            top10.append(float(ei[idx].sum() / ei.sum().clamp(min=1e-9)))
    return {"psnr": np.array(psnr), "err": np.array(err), "b": np.array(sc),
            "pix_r": np.array(pix_r), "top10": np.array(top10)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, choices=list(INIT))
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=0,
                   help="seed of the fine-tuned run to start from; also seeds "
                        "this fine-tune (0 reproduces the original run)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--lam", type=float, default=0.3)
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

    src_run = ROOT / "runs" / INIT[args.init].format(args.seed)
    ckpt = torch.load(src_run / "best.pt", map_location=dev)
    cfg, t2 = ckpt["config"], ckpt["config"]["task2"]
    model = UncNet(load_checkpoint_model(ckpt)).to(dev)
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
                            seed=2 + 100 * args.seed,
                            p_clean=t2["p_clean"], p_drop=t2["p_drop"],
                            min_severity=t2["min_severity"],
                            artifacts=tuple(t2["artifacts"]))
    total = (len(ds) // args.batch_size) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW(
        [{"params": model.base.parameters(), "lr": args.lr},
         {"params": model.head.parameters(), "lr": args.head_lr}],
        betas=(0.9, 0.999), weight_decay=1e-4)
    warm = min(200, total // 4 + 1)

    def lr_at(st):
        if st < warm:
            return (st + 1) / warm
        q = (st - warm) / max(1, total - warm)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log(f"uncertainty fine-tune {args.run_name} from {src_run.name} (mode "
        f"{model.mode}): {len(train_subjects)} train subjects, {total} steps,"
        f" lam {args.lam}")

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
        run_l1 = run_nll = run_b = run_n = 0
        for x, y, target, r in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            target, r = target.to(dev), r.to(dev)
            with autocast(dev):
                pred, s = model(x, target, r)
            pred, s = pred.float(), s.float()
            l1 = F.l1_loss(pred, y)
            nll = ((pred.detach() - y).abs() * torch.exp(-s) + s).mean()
            loss = l1 + ssim_loss(pred, y) + args.lam * nll
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_l1 += l1.item()
            run_nll += nll.item()
            run_b += s.exp().mean().item()
            run_n += 1
            step += 1
            if step % 100 == 0 or step <= 3:
                log(f"epoch {epoch} step {step}/{total} l1 {run_l1/run_n:.4f}"
                    f" nll {run_nll/run_n:.4f} mean_b {run_b/run_n:.4f} "
                    f"{(time.time()-t0)/step:.3f}s/step")
            if step >= total:
                done = True
                break
    torch.save({"base": model.base.state_dict(),
                "head": model.head.state_dict(), "config": cfg,
                "finetuned_from": src_run.name, "step": step},
               run_dir / "best.pt")
    log(f"training done in {(time.time()-t0)/60:.1f} min -> best.pt")

    model.eval()
    subjects = read_split(ROOT / "splits/val.txt")[:args.eval_subjects]
    store = _SliceStore(ROOT / "data/slices", subjects)
    std = dict(store=store, limit_items=args.eval_limit_items)
    conds = [("clean", Task2EvalDataset(condition="clean", **std)),
             ("drop", Task2EvalDataset(condition=("rician", 1.0),
                                       action="drop", **std)),
             ("misalign1", Task2EvalDataset(condition=(MISALIGN, 1 / 3), **std)),
             ("misalign2", Task2EvalDataset(condition=(MISALIGN, 2 / 3), **std)),
             ("misalign3", Task2EvalDataset(condition=(MISALIGN, 1.0), **std)),
             ("rician/sev", Task2EvalDataset(condition=("rician", 1.0), **std)),
             ("motion/sev", Task2EvalDataset(condition=("motion", 1.0), **std)),
             ("bias/sev", Task2EvalDataset(condition=("bias", 1.0), **std)),
             ("tp/s3", RegResEval(condition=("tp", 3), **std)),
             ("tp/s5", RegResEval(condition=("tp", 5), **std)),
             ("ip0/s5", RegResEval(condition=("ip0", 5), **std))]
    variants = [False] + ([True] if model.mode != "blind" else [])
    res, raw, t1 = {}, {}, time.time()
    log("  condition     r     psnr    err      b     b/err  pix_r  img_r "
        " top10  detect")
    for name, d in conds:
        for ones in variants:
            if ones and not name.startswith("misalign"):
                continue
            dl = DataLoader(d, batch_size=32, shuffle=False,
                            num_workers=args.num_workers)
            o = eval_condition(model, dl, dev, r_ones=ones)
            key = f"{name}|{'ones' if ones else 'true'}"
            raw[key] = o
            ref = raw.get("clean|true")
            det = float((o["b"] > ref["b"]).mean()) \
                if ref is not None and name != "clean" \
                and len(ref["b"]) == len(o["b"]) else float("nan")
            row = {"psnr": float(o["psnr"].mean()),
                   "err": float(o["err"].mean()), "b": float(o["b"].mean()),
                   "pix_r": float(o["pix_r"].mean()),
                   "img_r": pearson(o["b"], o["err"]),
                   "top10": float(o["top10"].mean()), "detect": det,
                   "n": int(len(o["b"]))}
            res[key] = row
            log(f"  {name:12s} {'ones' if ones else 'true'} {row['psnr']:7.3f}"
                f" {row['err']:.4f} {row['b']:.4f} {row['b']/row['err']:6.3f}"
                f" {row['pix_r']:6.3f} {row['img_r']:6.3f} {row['top10']:6.3f}"
                f" {det:6.3f}  [{time.time()-t1:.0f}s]")
    (run_dir / "eval_uncertainty.json").write_text(json.dumps(
        {"run": args.run_name, "init": src_run.name,
         "n_subjects": len(subjects), "lam": args.lam, "results": res},
        indent=1))
    log(f"SUMMARY {args.run_name} done -> eval_uncertainty.json")


if __name__ == "__main__":
    main()
