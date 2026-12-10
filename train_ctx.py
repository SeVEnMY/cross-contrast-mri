"""Train a Task 2b model from scratch with through-plane context and/or the
anchor code (context.py).

Same recipe, schedule, sampling seed and loader order as train_task2.py
(AdamW + warmup/cosine, bf16 AMP, L1 + (1 - SSIM), 20 epochs x batch 16,
best.pt = best ``mixed_psnr_avg`` on the full val split), so the runs are
directly comparable with the Task 2b blind / oracle runs of the same seed:

    task2.context: W    window half-width (0 = 2D, the Task 2b input)
    task2.mode:         blind | anchor

Anchor models get the one-hot anchor code (the aligned source 1 - k of
each val item; on clean items 1 - k of the item's fixed source draw).
LPIPS and sample grids are skipped.

    python train_ctx.py --config configs/nafnet32_ctx3_anchor_seed0.yaml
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
from torch.utils.data import DataLoader

from context import ContextEvalDataset, ContextTrainDataset
from data import CONTRASTS, TASK2_ARTIFACTS, _SliceStore, read_split
from metrics import masked_psnr, masked_ssim, ssim_loss
from reliability import build_task2_model
from train_task2 import MIN_MASK_PIXELS, Logger, autocast

ROOT = Path(__file__).parent


def anchor_code(k, dev):
    code = torch.zeros(len(k), 2, device=dev)
    code[torch.arange(len(k), device=dev), 1 - k.to(dev)] = 1.0
    return code


@torch.no_grad()
def evaluate(model, loader, device):
    was_training = model.training
    model.eval()
    agg, n_skipped = {}, 0
    for x, y, target, mask, r, k in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        target = target.to(device)
        code = anchor_code(k, device) if model.mode == "anchor" else None
        with autocast(device):
            pred, _ = model(x, target, code)
        ps = masked_psnr(pred.float(), y, mask)
        ss = masked_ssim(pred.float(), y, mask)
        valid = mask.flatten(1).sum(1) >= MIN_MASK_PIXELS
        n_skipped += int((~valid).sum())
        for t in range(3):
            sel = (target == t) & valid
            if sel.any():
                a = agg.setdefault(t, [0.0, 0.0, 0])
                a[0] += ps[sel].sum().item()
                a[1] += ss[sel].sum().item()
                a[2] += int(sel.sum())
    out, tp, ts, tn = {}, 0.0, 0.0, 0
    for t, (p_sum, s_sum, n) in sorted(agg.items()):
        out[f"psnr_{CONTRASTS[t]}"] = p_sum / n
        out[f"ssim_{CONTRASTS[t]}"] = s_sum / n
        tp, ts, tn = tp + p_sum, ts + s_sum, tn + n
    out["psnr_avg"] = tp / max(1, tn)
    out["ssim_avg"] = ts / max(1, tn)
    out["n_items"] = tn
    out["n_skipped_small_mask"] = n_skipped
    model.train(was_training)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--limit-val-subjects", type=int, default=None)
    p.add_argument("--limit-val-items", type=int, default=None)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_name = cfg["run_name"]
    tc, t2 = cfg["train"], cfg["task2"]
    assert t2["mode"] in ("blind", "anchor"), t2["mode"]
    W = int(t2.get("context", 0))
    epochs = args.epochs or tc["epochs"]
    batch_size = args.batch_size or tc["batch_size"]
    num_workers = tc["num_workers"] if args.num_workers is None \
        else args.num_workers
    seed, device = cfg["seed"], args.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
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
    artifacts = tuple(t2["artifacts"])
    assert all(a in TASK2_ARTIFACTS for a in artifacts), artifacts
    t0 = time.time()
    train_ds = ContextTrainDataset(
        slices_dir, train_subjects, seed=seed, p_clean=t2["p_clean"],
        p_drop=t2["p_drop"], min_severity=t2["min_severity"],
        artifacts=artifacts, context=W, no_anchor=t2["mode"] != "anchor")
    val_store = _SliceStore(slices_dir, val_subjects)
    val_sets = {c: ContextEvalDataset(store=val_store, condition=c,
                                      limit_items=args.limit_val_items,
                                      mask_protocol=cfg["val"].get(
                                          "mask", "head_fov"),
                                      artifacts=artifacts, context=W)
                for c in ("clean", "mixed")}
    log.log(f"subjects: train {len(train_subjects)}, val {len(val_subjects)};"
            f" loaded in {time.time()-t0:.0f}s: {len(train_ds)} train slices,"
            f" {len(val_sets['clean'])} val items/condition; context W={W}")

    model = build_task2_model(cfg).to(device)
    log.log(f"model {cfg['model']} mode={model.mode} n_src={model.n_src}: "
            f"{sum(q.numel() for q in model.parameters())/1e6:.2f}M params")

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
        q = (step - warmup) / max(1, total_steps - warmup)
        return tc["min_lr"] + (tc["lr"] - tc["min_lr"]) * 0.5 * (
            1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_at(s) / tc["lr"])
    ssim_w = cfg["loss"]["ssim_weight"]

    best, step, ema, done = -1.0, 0, None, False
    metrics_f = open(run_dir / "metrics.jsonl", "a", buffering=1)
    for epoch in range(epochs):
        if done:
            break
        train_ds.set_epoch(epoch)
        gen = torch.Generator().manual_seed(seed * 7919 + epoch)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers,
                            pin_memory=device == "cuda", generator=gen,
                            drop_last=True, persistent_workers=False)
        model.train()
        run_l1 = run_ss = run_n = 0
        ep_t0 = st_t0 = time.time()
        for x, y, target, code in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            target = target.to(device)
            code = code.to(device) if model.mode == "anchor" else None
            with autocast(device, tc["amp"]):
                pred, _ = model(x, target, code)
                l1 = F.l1_loss(pred.float(), y)
                ss = ssim_loss(pred.float(), y)
                loss = l1 + ssim_w * ss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            dt = time.time() - st_t0
            st_t0 = time.time()
            ema = dt if ema is None else 0.95 * ema + 0.05 * dt
            run_l1 += l1.item()
            run_ss += ss.item()
            run_n += 1
            step += 1
            if step % 50 == 0 or (args.max_steps and step <= 5):
                log.log(f"epoch {epoch} step {step}/{total_steps} "
                        f"l1 {run_l1/run_n:.4f} ssim_loss {run_ss/run_n:.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} {ema:.3f}s/step")
            if step >= total_steps:
                done = True
                break
        val = {}
        for cond, ds in val_sets.items():
            res = evaluate(model, DataLoader(
                ds, batch_size=cfg["val"]["batch_size"], shuffle=False,
                num_workers=num_workers), device)
            val.update({f"{cond}_{k}": v for k, v in res.items()})
        rec = {"epoch": epoch, "step": step,
               "train_l1": run_l1 / max(1, run_n),
               "train_ssim_loss": run_ss / max(1, run_n),
               "epoch_sec": time.time() - ep_t0, **val}
        metrics_f.write(json.dumps(rec) + "\n")
        log.log(f"epoch {epoch} done: " + " ".join(
            f"{k} {v:.4f}" for k, v in val.items()
            if "n_items" not in k and "n_skipped" not in k))
        ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "step": step, "config": cfg, "val": val}
        torch.save(ckpt, run_dir / "last.pt")
        if val["mixed_psnr_avg"] > best:
            best = val["mixed_psnr_avg"]
            torch.save(ckpt, run_dir / "best.pt")
            log.log(f"new best mixed_psnr_avg {best:.4f} -> best.pt")

    fresh = build_task2_model(cfg).to(device)
    fresh.load_state_dict(
        torch.load(run_dir / "last.pt", map_location=device)["model"])
    fresh.eval()
    model.eval()
    x, y, target, mask, r, k = val_sets["mixed"][0]
    tgt = torch.tensor([target], device=device)
    code = anchor_code(torch.tensor([k]), device) \
        if model.mode == "anchor" else None
    with torch.no_grad():
        a = fresh(x[None].to(device), tgt, code)[0].float()
        b = model(x[None].to(device), tgt, code)[0].float()
    diff = (a - b).abs().max().item()
    log.log(f"checkpoint round-trip: max|diff| = {diff:.2e}")
    assert diff < 1e-3, "checkpoint reload mismatch"
    log.log(f"SUMMARY run={run_name} mode={model.mode} context={W} "
            f"steps={step} sec_per_step={ema:.3f} best_mixed_psnr={best:.4f}"
            f" total_min={(time.time()-t0)/60:.1f}")


if __name__ == "__main__":
    main()
