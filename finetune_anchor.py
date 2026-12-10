"""Anchor-conditioned synthesis: decouple geometric designation from reliability.

Findings this builds on (Sections 8.4-8.6 of the method doc):
  * one bit of side information ("which source is the reference") recovers
    ~90% of the oracle gain on misalignment, which nothing in the input can
    supply (the two sources are both genuine slices: unidentifiable);
  * delivering that bit through the RELIABILITY channel (flag r = 0.4 on the
    non-reference source) costs up to ~0.6 dB on clean inputs when the
    flagged source is the target's dominant one, and hurts when the
    reference itself has an intensity corruption.

The geometry reference is known by protocol (the scan the synthetic image
is meant to sit on). So give the network that bit as its own input, with
its own meaning: a one-hot ANCHOR code saying which source defines the
target grid. Training sampling is the Task 2b mixture, except that
misalignment is only ever applied to the NON-anchor source (by definition
the anchor is on the target grid); intensity artifacts and drops hit either
source independently of the anchor (a drop never removes the anchor: the
reference scan exists by construction). The network has to learn when the
anchor matters (sources conflict geometrically) and when it does not.

Initialised from the Task 2b BLIND checkpoint with the two new input
channels zero-initialised, so step 0 reproduces the blind network exactly.
``--no-anchor`` trains the same number of steps on the same data with the
code held at zero: the control for "just more training".

    python finetune_anchor.py --run-name nafnet32_anchorft_seed0
    python finetune_anchor.py --run-name nafnet32_anchorft_ctrl_seed0 --no-anchor
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from corruptions import corrupt, reliability_from_severity
from data import (MISALIGN, Task2EvalDataset, Task2TrainDataset, _SliceStore,
                  misaligned_source, read_split)
from eval_uncertainty_full import mmean
from metrics import ssim_loss
from reliability import build_task2_model
from train_task2 import autocast

ROOT = Path(__file__).parent


class AnchorTrainDataset(Task2TrainDataset):
    """Task 2b sampling plus a one-hot anchor code (2,).

    Same random stream as Task2TrainDataset for everything it draws; the
    anchor of non-misalignment items comes from a separate stream."""

    no_anchor = False

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        g = np.random.default_rng([self.seed, self.epoch, idx, 7331])
        stack = self.store.slice_contrasts(idx)
        target = int(rng.integers(0, 3))
        flipped = rng.random() < 0.5
        if flipped:
            stack = stack[:, :, ::-1]
        src = [c for c in range(3) if c != target]
        x = np.ascontiguousarray(stack[src])
        y = np.ascontiguousarray(stack[target:target + 1])
        r = np.ones(2, dtype=np.float32)
        u = rng.random()
        k = int(rng.integers(0, 2))
        anchor = int(g.integers(0, 2))
        if u < self.p_clean:
            pass
        elif u < self.p_clean + self.p_drop:
            x[k] = 0.0
            r[k] = 0.0
            anchor = 1 - k
        else:
            art = self.artifacts[int(rng.integers(0, len(self.artifacts)))]
            sev = float(rng.uniform(self.min_severity, 1.0))
            if art == MISALIGN:
                sign = 1 if rng.random() < 0.5 else -1
                nb, sev = misaligned_source(self.store, idx, src[k], sev, sign)
                x[k] = nb[:, ::-1] if flipped else nb
                anchor = 1 - k
            else:
                x[k] = corrupt(x[k], art, sev, rng)
            r[k] = reliability_from_severity(sev)
        code = np.zeros(2, dtype=np.float32)
        if not self.no_anchor:
            code[anchor] = 1.0
        return (torch.from_numpy(x), torch.from_numpy(y), target,
                torch.from_numpy(code))


def anchor_model_from_blind(ckpt, run_name):
    """Mode-"anchor" model whose backbone is the blind checkpoint, with the
    extra input channels of the first layer zero-initialised."""
    cfg = copy.deepcopy(ckpt["config"])
    assert cfg["task2"]["mode"] == "blind", cfg["task2"]["mode"]
    cfg["task2"]["mode"] = "anchor"
    cfg["run_name"] = run_name
    model = build_task2_model(cfg)
    sd, own = ckpt["model"], model.state_dict()
    grown = []
    for key, w in own.items():
        v = sd[key]
        if v.shape != w.shape:
            assert v.dim() == 4 and v.shape[1] + 2 == w.shape[1] \
                and v.shape[0] == w.shape[0], (key, v.shape, w.shape)
            pad = torch.zeros(v.shape[0], 2, *v.shape[2:], dtype=v.dtype)
            sd = dict(sd)
            sd[key] = torch.cat([v, pad], dim=1)
            grown.append(key)
    assert len(grown) == 1, grown
    model.load_state_dict(sd)
    return model, cfg, grown[0]


@torch.no_grad()
def quick_val(model, store, dev, limit_items, num_workers):
    """PSNR on clean and misalign-3 (anchor on the aligned source), and on
    misalign-3 with the code zeroed: the code's effect in one line."""
    model.eval()
    out = {}
    for name, cond in (("clean", "clean"), ("misalign3", (MISALIGN, 1.0))):
        ds = Task2EvalDataset(condition=cond, store=store,
                              limit_items=limit_items)
        dl = DataLoader(ds, batch_size=16, shuffle=False,
                        num_workers=num_workers)
        acc = {"anchor": [], "zero": []}
        for x, y, target, mask, r in dl:
            x, y, target = x.to(dev), y.to(dev)[:, 0], target.to(dev)
            r = r.to(dev)
            mf = mask.to(dev)[:, 0].float()
            # corrupted source k = the one with r < 1 (k = 0 on clean, so
            # the anchor there is source 1)
            k = (r[:, 1] < 1.0).long()
            code = torch.zeros_like(r)
            code[torch.arange(len(k), device=dev), 1 - k] = 1.0
            with autocast(dev):
                pa = model(x, target, code)[0].float()[:, 0]
                pz = model(x, target, torch.zeros_like(r))[0].float()[:, 0]
            for key, pr in (("anchor", pa), ("zero", pz)):
                ps = 10 * torch.log10(
                    64.0 / mmean((pr - y) ** 2, mf).clamp(min=1e-12))
                acc[key].append(ps[mf.flatten(1).sum(1) >= 100].cpu())
        for key, v in acc.items():
            out[f"{name}_{key}"] = float(torch.cat(v).mean())
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=0,
                   help="seed of the Task 2b blind run to start from")
    p.add_argument("--no-anchor", action="store_true")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum", type=int, default=1,
                   help="micro-batches per optimizer step (NAFNet uses "
                        "LayerNorm, so batch 8 x accum 2 == batch 16)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--val-subjects", type=int, default=20)
    p.add_argument("--val-items", type=int, default=1500)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)  # shares a 12.75-core quota with other jobs

    src_run = ROOT / "runs" / f"nafnet32_task2b_blind_seed{args.seed}"
    ckpt = torch.load(src_run / "best.pt", map_location="cpu")
    model, cfg, grown = anchor_model_from_blind(ckpt, args.run_name)
    model = model.to(dev)
    t2 = cfg["task2"]
    cfg["anchor_ft"] = {"from": src_run.name, "no_anchor": args.no_anchor,
                        "epochs": args.epochs, "lr": args.lr}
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
    ds = AnchorTrainDataset(ROOT / "data/slices", train_subjects,
                            seed=3 + 100 * args.seed,
                            p_clean=t2["p_clean"], p_drop=t2["p_drop"],
                            min_severity=t2["min_severity"],
                            artifacts=tuple(t2["artifacts"]))
    ds.no_anchor = args.no_anchor
    val_store = _SliceStore(ROOT / "data/slices",
                            read_split(ROOT / "splits/val.txt")
                            [:args.val_subjects])
    steps_per_epoch = len(ds) // (args.batch_size * args.accum)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.999), weight_decay=1e-4)
    warm = min(300, total // 4 + 1)

    def lr_at(st):
        if st < warm:
            return (st + 1) / warm
        q = (st - warm) / max(1, total - warm)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log(f"anchor fine-tune {args.run_name} from {src_run.name} (grown "
        f"{grown}; no_anchor={args.no_anchor}): {len(train_subjects)} "
        f"train subjects, {total} steps, lr {args.lr}")
    v0 = quick_val(model, val_store, dev, args.val_items, args.num_workers)
    log("step 0 val " + " ".join(f"{k} {v:.3f}" for k, v in v0.items()))
    hist = [{"step": 0, **v0}]

    step, t0, done = 0, time.time(), False
    for epoch in range(args.epochs):
        if done:
            break
        ds.set_epoch(epoch)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True,
                            drop_last=True,
                            generator=torch.Generator().manual_seed(
                                1000 * args.seed + epoch))
        model.train()
        run_l1 = run_n = micro = 0
        opt.zero_grad(set_to_none=True)
        for x, y, target, code in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            target, code = target.to(dev), code.to(dev)
            with autocast(dev):
                pred, _ = model(x, target, code)
                l1 = F.l1_loss(pred.float(), y)
                loss = l1 + ssim_loss(pred.float(), y)
            (loss / args.accum).backward()
            run_l1 += l1.item()
            run_n += 1
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0 or step <= 3:
                log(f"epoch {epoch} step {step}/{total} l1 {run_l1/run_n:.4f}"
                    f" lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time()-t0)/step:.3f}s/step")
            if step >= total:
                done = True
                break
        v = quick_val(model, val_store, dev, args.val_items, args.num_workers)
        hist.append({"step": step, "epoch": epoch, **v})
        log(f"epoch {epoch} val " + " ".join(f"{k} {x:.3f}"
                                             for k, x in v.items()))
        torch.save({"model": model.state_dict(), "epoch": epoch, "step": step,
                    "config": cfg, "finetuned_from": src_run.name},
                   run_dir / "last.pt")
    # no checkpoint selection: the final weights are the result
    (run_dir / "last.pt").rename(run_dir / "best.pt")
    (run_dir / "val_history.json").write_text(json.dumps(hist, indent=1))
    log(f"SUMMARY {args.run_name} steps={step} "
        f"min={(time.time()-t0)/60:.1f} -> best.pt")


if __name__ == "__main__":
    main()
