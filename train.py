"""Train a Task 1 (missing-contrast synthesis) baseline.

Config-driven (YAML, see configs/). One run = one model, one seed, the
shared recipe from TRAINING.md: AdamW + linear-warmup/cosine, bf16 AMP,
loss = L1 + (1 - SSIM) on the full image in z-score space, per-epoch
validation (masked PSNR/SSIM per target contrast; LPIPS on a fixed
12-subject val subset), sample grids, last/best checkpoints.

Usage:
    python train.py --config configs/unet_task1_seed0.yaml
    python train.py --config configs/unet_task1_seed0.yaml \
        --run-name smoke_unet --max-steps 300 --limit-train-subjects 12 \
        --limit-val-subjects 4 --epochs 1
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

from data import CONTRASTS, TrainSliceDataset, ValSliceDataset, read_split
from metrics import LPIPSScorer, masked_psnr, masked_ssim, ssim_loss
from models import build_model

ROOT = Path(__file__).parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--limit-val-subjects", type=int, default=None)
    p.add_argument("--no-lpips", action="store_true")
    return p.parse_args()


class Logger:
    def __init__(self, run_dir):
        self.f = open(run_dir / "train.log", "a", buffering=1)

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


@torch.no_grad()
def evaluate(model, loader, device, lpips_scorer=None, lpips_loader=None):
    model.eval()
    agg = {}  # target -> [psnr_sum, ssim_sum, n]
    for x, y, target, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        target = target.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        ps = masked_psnr(pred.float(), y, mask)
        ss = masked_ssim(pred.float(), y, mask)
        for t in range(3):
            sel = target == t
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
    out["psnr_avg"] = tot_p / tot_n
    out["ssim_avg"] = tot_s / tot_n
    if lpips_scorer is not None and lpips_loader is not None:
        vals = []
        for x, y, target, mask in lpips_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            vals.append(lpips_scorer.score(pred.float(), y).cpu())
        out["lpips_avg"] = torch.cat(vals).mean().item()
    model.train()
    return out


def save_grid(model, val_ds, device, path, rows=4):
    """Fixed val samples: [in_a, in_b, target, pred, |err|] tiles per row."""
    model.eval()
    n_subj0 = val_ds.store.stacks[0].shape[1]
    picks = []
    mid0 = n_subj0 // 2
    for t in range(3):
        picks.append((mid0, t))
    if len(val_ds.store.subjects) > 1:
        base = n_subj0
        mid1 = val_ds.store.stacks[1].shape[1] // 2
        picks.append((base + mid1, 1))
    tiles = []
    with torch.no_grad():
        for flat_i, t in picks[:rows]:
            j = flat_i * 3 + t
            x, y, target, mask = val_ds[j]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x[None].to(device))[0].float().cpu()
            err = (pred - y).abs()
            row = [x[0], x[1], y[0], pred[0], err[0]]
            tiles.append(torch.stack(row))
    grid = torch.cat([torch.cat(list(r), dim=1) for r in tiles], dim=0)
    img = ((grid.clamp(-3, 3) + 3) / 6 * 255).byte().numpy()
    Image.fromarray(img).save(path)
    model.train()


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_name = args.run_name or cfg["run_name"]
    epochs = args.epochs or cfg["train"]["epochs"]
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)
    log = Logger(run_dir)
    log.log(f"run {run_name}: config={cfg}")

    slices_dir = ROOT / cfg["data"]["slices_dir"]
    splits_dir = ROOT / cfg["data"]["splits_dir"]
    train_subjects = read_split(splits_dir / "train.txt")
    val_subjects = read_split(splits_dir / "val.txt")
    if args.limit_train_subjects:
        train_subjects = train_subjects[:args.limit_train_subjects]
    if args.limit_val_subjects:
        val_subjects = val_subjects[:args.limit_val_subjects]
    log.log(f"subjects: train {len(train_subjects)}, val {len(val_subjects)}")

    t0 = time.time()
    train_ds = TrainSliceDataset(slices_dir, train_subjects, seed=seed)
    val_ds = ValSliceDataset(slices_dir, val_subjects)
    log.log(f"dataset loaded in {time.time()-t0:.0f}s: "
            f"{len(train_ds)} train slices, {len(val_ds)} val items")

    lpips_scorer, lpips_loader = None, None
    if not args.no_lpips:
        lpips_subjects = val_subjects[:cfg["val"]["lpips_subjects"]]
        lpips_ds = ValSliceDataset(slices_dir, lpips_subjects)
        lpips_loader = DataLoader(lpips_ds, batch_size=cfg["val"]["batch_size"],
                                  shuffle=False, num_workers=4)
        lpips_scorer = LPIPSScorer(device)
        log.log(f"LPIPS on {len(lpips_subjects)} val subjects "
                f"({len(lpips_ds)} items)")

    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.log(f"model {cfg['model']}: {n_params/1e6:.1f}M params")

    tc = cfg["train"]
    steps_per_epoch = math.ceil(len(train_ds) / tc["batch_size"])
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
        loader = DataLoader(train_ds, batch_size=tc["batch_size"],
                            shuffle=True, num_workers=tc["num_workers"],
                            pin_memory=True, generator=gen, drop_last=True)
        model.train()
        run_l1 = run_ss = run_n = 0
        ep_t0 = time.time()
        for x, y, target in loader:
            step_t0 = time.time()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=tc["amp"]):
                pred = model(x)
                l1 = F.l1_loss(pred.float(), y)
                ss = ssim_loss(pred.float(), y)
                loss = l1 + ssim_w * ss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            dt = time.time() - step_t0
            step_time_ema = dt if step_time_ema is None \
                else 0.95 * step_time_ema + 0.05 * dt
            run_l1 += l1.item()
            run_ss += ss.item()
            run_n += 1
            step += 1
            if step % 50 == 0:
                log.log(f"epoch {epoch} step {step}/{total_steps} "
                        f"l1 {run_l1/run_n:.4f} ssim_loss {run_ss/run_n:.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} "
                        f"{step_time_ema:.3f}s/step")
            if args.max_steps and step >= args.max_steps:
                done = True
                break
        val_loader = DataLoader(val_ds, batch_size=cfg["val"]["batch_size"],
                                shuffle=False, num_workers=4)
        val = evaluate(model, val_loader, device, lpips_scorer, lpips_loader)
        rec = {"epoch": epoch, "step": step,
               "train_l1": run_l1 / max(1, run_n),
               "train_ssim_loss": run_ss / max(1, run_n),
               "epoch_sec": time.time() - ep_t0, **val}
        metrics_f.write(json.dumps(rec) + "\n")
        log.log(f"epoch {epoch} done: " + " ".join(
            f"{k} {v:.4f}" for k, v in val.items()))
        save_grid(model, val_ds, device,
                  run_dir / "samples" / f"epoch_{epoch:03d}.png")
        ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "step": step, "config": cfg, "val": val}
        torch.save(ckpt, run_dir / "last.pt")
        if val["psnr_avg"] > best_psnr:
            best_psnr = val["psnr_avg"]
            torch.save(ckpt, run_dir / "best.pt")
            log.log(f"new best psnr_avg {best_psnr:.4f} -> best.pt")

    # checkpoint round-trip verification (fresh model, same batch)
    fresh = build_model(cfg["model"]).to(device)
    fresh.load_state_dict(torch.load(run_dir / "last.pt")["model"])
    fresh.eval()
    x, y, target, mask = val_ds[0]
    with torch.no_grad():
        a = fresh(x[None].to(device)).float()
        model.eval()
        b = model(x[None].to(device)).float()
    max_diff = (a - b).abs().max().item()
    log.log(f"checkpoint round-trip: max|diff| vs in-memory model = {max_diff:.2e}")
    assert max_diff < 1e-3, "checkpoint reload mismatch"
    log.log(f"SUMMARY run={run_name} steps={step} "
            f"sec_per_step={step_time_ema:.3f} best_psnr={best_psnr:.4f} "
            f"total_min={(time.time()-t0)/60:.1f}")


if __name__ == "__main__":
    main()
