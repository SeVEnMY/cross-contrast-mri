"""Train a Task 2 model (one source contrast corrupted or dropped).

Same recipe as train.py / TRAINING.md (AdamW + warmup/cosine, bf16 AMP,
loss = L1 + (1 - SSIM) in z-score space), plus:

- online degradation of one source (data.Task2TrainDataset);
- the model is a reliability.ReliabilityConditionedNet in one of three
  modes (config ``task2.mode``): blind / oracle / inferred;
- ``inferred`` adds ``loss.reliability_weight * L1(r_hat, r_true)``;
- per-epoch validation on two fixed conditions over the full val split:
  ``clean`` and ``mixed`` (a fixed pseudo-random artifact x level per
  item), metrics inside the ``val.mask`` protocol mask (default
  ``head_fov``, see data.metric_mask). ``best.pt`` = best ``mixed_psnr_avg``. The full severity grid and
  the keep-vs-drop comparison are run afterwards by eval_task2.py.

train.py is left untouched so Task 1 runs stay reproducible.

Usage:
    python train_task2.py --config configs/nafnet32_task2_inferred_seed0.yaml
    # CPU smoke (see scripts/smoke_task2.sh):
    python train_task2.py --config ... --device cpu --max-steps 6 \
        --batch-size 2 --limit-train-subjects 2 --limit-val-subjects 1 \
        --limit-val-items 16 --epochs 1 --no-lpips
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from corruptions import ARTIFACTS
from data import (CONTRASTS, TASK2_ARTIFACTS, Task2EvalDataset,
                  Task2TrainDataset, _SliceStore, read_split)
from metrics import LPIPSScorer, masked_psnr, masked_ssim, ssim_loss
from reliability import build_task2_model

ROOT = Path(__file__).parent
MIN_MASK_PIXELS = 100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--limit-val-subjects", type=int, default=None)
    p.add_argument("--limit-val-items", type=int, default=None)
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    return p.parse_args()


class Logger:
    def __init__(self, run_dir):
        self.f = open(run_dir / "train.log", "a", buffering=1)

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def autocast(device, enabled=True):
    return torch.autocast(device_type=device, dtype=torch.bfloat16,
                          enabled=enabled and device == "cuda")


@torch.no_grad()
def evaluate(model, loader, device, lpips_scorer=None, lpips_loader=None):
    """Masked PSNR/SSIM per target contrast over ``loader``; reliability
    MAE when the model predicts it; LPIPS over ``lpips_loader`` if given."""
    was_training = model.training
    model.eval()
    agg = {}  # target -> [psnr_sum, ssim_sum, n]
    r_err, r_n, n_skipped = 0.0, 0, 0
    for x, y, target, mask, r in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        target, r = target.to(device), r.to(device)
        with autocast(device):
            pred, r_hat = model(x, target, r)
        ps = masked_psnr(pred.float(), y, mask)
        ss = masked_ssim(pred.float(), y, mask)
        if r_hat is not None:
            r_err += (r_hat.float() - r).abs().sum().item()
            r_n += r.numel()
        # a (near-)empty mask has no defined PSNR; leave such items out
        valid = mask.flatten(1).sum(1) >= MIN_MASK_PIXELS
        n_skipped += int((~valid).sum())
        for t in range(3):
            sel = (target == t) & valid
            if sel.any():
                a = agg.setdefault(t, [0.0, 0.0, 0])
                a[0] += ps[sel].sum().item()
                a[1] += ss[sel].sum().item()
                a[2] += int(sel.sum())
    out = {}
    tot_p = tot_s = tot_n = 0
    for t in range(3):
        if t in agg:
            p_sum, s_sum, n = agg[t]
            out[f"psnr_{CONTRASTS[t]}"] = p_sum / n
            out[f"ssim_{CONTRASTS[t]}"] = s_sum / n
            tot_p += p_sum
            tot_s += s_sum
            tot_n += n
    out["psnr_avg"] = tot_p / max(1, tot_n)
    out["ssim_avg"] = tot_s / max(1, tot_n)
    out["n_items"] = tot_n
    out["n_skipped_small_mask"] = n_skipped
    if r_n:
        out["r_mae"] = r_err / r_n
    if lpips_scorer is not None and lpips_loader is not None:
        vals = []
        for x, y, target, mask, r in lpips_loader:
            x, y = x.to(device), y.to(device)
            with autocast(device):
                pred, _ = model(x, target.to(device), r.to(device))
            vals.append(lpips_scorer.score(pred.float(), y).cpu())
        out["lpips_avg"] = torch.cat(vals).mean().item()
    model.train(was_training)
    return out


def save_grid(model, ds, device, path, rows=6):
    """Fixed 'mixed' val items: [src_a, src_b, target, pred, |err|] rows."""
    was_training = model.training
    model.eval()
    n = len(ds)
    picks = sorted({int(round(f * (n - 1)))
                    for f in np.linspace(0.1, 0.9, rows)})
    tiles = []
    with torch.no_grad():
        for j in picks:
            x, y, target, mask, r = ds[j]
            with autocast(device):
                pred, _ = model(x[None].to(device),
                                torch.tensor([target], device=device),
                                r[None].to(device))
            pred = pred[0].float().cpu()
            tiles.append(torch.cat(
                [x[0], x[1], y[0], pred[0], (pred - y).abs()[0]], dim=1))
    grid = torch.cat(tiles, dim=0)
    img = ((grid.clamp(-3, 3) + 3) / 6 * 255).byte().numpy()
    Image.fromarray(img).save(path)
    model.train(was_training)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_name = args.run_name or cfg["run_name"]
    epochs = args.epochs or cfg["train"]["epochs"]
    tc, t2 = cfg["train"], cfg["task2"]
    batch_size = args.batch_size or tc["batch_size"]
    num_workers = tc["num_workers"] if args.num_workers is None \
        else args.num_workers
    seed = cfg["seed"]
    device = args.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)
    log = Logger(run_dir)
    log.log(f"run {run_name}: device={device} config={cfg}")

    slices_dir = ROOT / cfg["data"]["slices_dir"]
    splits_dir = ROOT / cfg["data"]["splits_dir"]
    train_subjects = read_split(splits_dir / "train.txt")
    val_subjects = read_split(splits_dir / "val.txt")
    if args.limit_train_subjects:
        train_subjects = train_subjects[:args.limit_train_subjects]
    if args.limit_val_subjects:
        val_subjects = val_subjects[:args.limit_val_subjects]
    log.log(f"subjects: train {len(train_subjects)}, val {len(val_subjects)}")

    artifacts = tuple(t2.get("artifacts", ARTIFACTS))
    assert all(a in TASK2_ARTIFACTS for a in artifacts), artifacts
    t0 = time.time()
    train_ds = Task2TrainDataset(
        slices_dir, train_subjects, seed=seed, p_clean=t2["p_clean"],
        p_drop=t2["p_drop"], min_severity=t2["min_severity"],
        artifacts=artifacts)
    val_store = _SliceStore(slices_dir, val_subjects)
    mask_protocol = cfg["val"].get("mask", "head_fov")
    val_sets = {c: Task2EvalDataset(store=val_store, condition=c,
                                    limit_items=args.limit_val_items,
                                    mask_protocol=mask_protocol,
                                    artifacts=artifacts)
                for c in ("clean", "mixed")}
    log.log(f"dataset loaded in {time.time()-t0:.0f}s: {len(train_ds)} "
            f"train slices, {len(val_sets['clean'])} val items/condition")

    def eval_loader(ds):
        return DataLoader(ds, batch_size=cfg["val"]["batch_size"],
                          shuffle=False, num_workers=num_workers)

    lpips_scorer, lpips_loader = None, None
    if not args.no_lpips:
        lpips_store = _SliceStore(
            slices_dir, val_subjects[:cfg["val"]["lpips_subjects"]])
        lpips_ds = Task2EvalDataset(store=lpips_store, condition="mixed",
                                    mask_protocol=mask_protocol,
                                    artifacts=artifacts)
        lpips_loader = eval_loader(lpips_ds)
        lpips_scorer = LPIPSScorer(device)
        log.log(f"LPIPS (mixed) on {len(lpips_store.subjects)} val subjects "
                f"({len(lpips_ds)} items)")

    model = build_task2_model(cfg).to(device)
    mode = model.mode
    n_params = sum(p.numel() for p in model.parameters())
    log.log(f"model {cfg['model']} mode={mode}: {n_params/1e6:.2f}M params")

    steps_per_epoch = len(train_ds) // batch_size
    total_steps = steps_per_epoch * epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"],
                            betas=tuple(tc["betas"]),
                            weight_decay=tc["weight_decay"])
    warmup = tc["warmup_steps"]

    def lr_at(step):
        if step < warmup:
            return tc["lr"] * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        cos = 0.5 * (1 + math.cos(math.pi * p))
        return tc["min_lr"] + (tc["lr"] - tc["min_lr"]) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_at(s) / tc["lr"])
    ssim_w = cfg["loss"]["ssim_weight"]
    rel_w = cfg["loss"]["reliability_weight"]
    rel_loss = cfg["loss"].get("reliability_loss", "l1")
    assert rel_loss in ("l1", "bce"), rel_loss

    best_psnr = -1.0
    step = 0
    step_time_ema = None
    metrics_f = open(run_dir / "metrics.jsonl", "a", buffering=1)
    done = False
    for epoch in range(epochs):
        if done:
            break
        train_ds.set_epoch(epoch)
        gen = torch.Generator().manual_seed(seed * 7919 + epoch)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers,
                            pin_memory=device == "cuda", generator=gen,
                            drop_last=True)
        model.train()
        run_l1 = run_ss = run_rel = run_n = 0
        ep_t0 = time.time()
        step_t0 = time.time()
        for x, y, target, r in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            target, r = target.to(device), r.to(device)
            with autocast(device, tc["amp"]):
                pred, r_hat = model(x, target, r)
                l1 = F.l1_loss(pred.float(), y)
                ss = ssim_loss(pred.float(), y)
                loss = l1 + ssim_w * ss
                rel = None
                if r_hat is not None:
                    if rel_loss == "bce":
                        rel = F.binary_cross_entropy_with_logits(
                            model.r_logit.float(), r)
                    else:
                        rel = F.l1_loss(r_hat.float(), r)
                    loss = loss + rel_w * rel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            # wall time per step INCLUDING data loading (unlike train.py's
            # compute-only EMA), so a dataloader bottleneck is visible
            dt = time.time() - step_t0
            step_t0 = time.time()
            step_time_ema = dt if step_time_ema is None \
                else 0.95 * step_time_ema + 0.05 * dt
            run_l1 += l1.item()
            run_ss += ss.item()
            run_rel += rel.item() if rel is not None else 0.0
            run_n += 1
            step += 1
            if step % 50 == 0 or (args.max_steps and step <= 5):
                log.log(f"epoch {epoch} step {step}/{total_steps} "
                        f"l1 {run_l1/run_n:.4f} ssim_loss {run_ss/run_n:.4f} "
                        f"rel_l1 {run_rel/run_n:.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} "
                        f"{step_time_ema:.3f}s/step")
            if args.max_steps and step >= args.max_steps:
                done = True
                break
        val = {}
        for cond, ds in val_sets.items():
            res = evaluate(model, eval_loader(ds), device,
                           lpips_scorer if cond == "mixed" else None,
                           lpips_loader if cond == "mixed" else None)
            val.update({f"{cond}_{k}": v for k, v in res.items()})
        rec = {"epoch": epoch, "step": step,
               "train_l1": run_l1 / max(1, run_n),
               "train_ssim_loss": run_ss / max(1, run_n),
               "train_rel_l1": run_rel / max(1, run_n),
               "epoch_sec": time.time() - ep_t0, **val}
        metrics_f.write(json.dumps(rec) + "\n")
        log.log(f"epoch {epoch} done: " + " ".join(
            f"{k} {v:.4f}" for k, v in val.items()
            if "n_items" not in k and "n_skipped" not in k))
        save_grid(model, val_sets["mixed"], device,
                  run_dir / "samples" / f"epoch_{epoch:03d}.png")
        ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "step": step, "config": cfg, "val": val}
        torch.save(ckpt, run_dir / "last.pt")
        if val["mixed_psnr_avg"] > best_psnr:
            best_psnr = val["mixed_psnr_avg"]
            torch.save(ckpt, run_dir / "best.pt")
            log.log(f"new best mixed_psnr_avg {best_psnr:.4f} -> best.pt")

    # checkpoint round-trip verification (fresh model, same item)
    fresh = build_task2_model(cfg).to(device)
    fresh.load_state_dict(
        torch.load(run_dir / "last.pt", map_location=device)["model"])
    fresh.eval()
    model.eval()
    x, y, target, mask, r = val_sets["mixed"][0]
    tgt = torch.tensor([target], device=device)
    with torch.no_grad():
        a = fresh(x[None].to(device), tgt, r[None].to(device))[0].float()
        b = model(x[None].to(device), tgt, r[None].to(device))[0].float()
    max_diff = (a - b).abs().max().item()
    log.log(f"checkpoint round-trip: max|diff| vs in-memory model = {max_diff:.2e}")
    assert max_diff < 1e-3, "checkpoint reload mismatch"
    log.log(f"SUMMARY run={run_name} mode={mode} steps={step} "
            f"sec_per_step={step_time_ema:.3f} best_mixed_psnr={best_psnr:.4f} "
            f"total_min={(time.time()-t0)/60:.1f}")


if __name__ == "__main__":
    main()
