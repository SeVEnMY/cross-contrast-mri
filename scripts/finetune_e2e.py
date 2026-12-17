"""End-to-end fine-tune of the learned slice matcher (LSM, slice_match.py)
and the 2.5D anchor net a25 (EXPERIMENT_LOG 16-16d).

The pair runs as at evaluation (scripts/eval_lsm.py --tiebreak): the LSM
scores the other source's slices at offsets -WM..WM against the anchor's
centre slice, picks one (slice_match.pick_offset, ties to 0), the other
source's window is re-centred on the pick (eval_ctx.hybrid_input) and a25
reads the anchor's window, the re-centred window and the anchor code.

Two arms, same data, schedule and seed:
  --arm joint   both nets train. Straight-through: the forward pass uses the
                hard pick (as at test), the gradient reaches the LSM through
                the softmax-weighted sum of the 2WM+1 re-centred inputs.
                Loss L1 + (1 - SSIM) + ce_weight * CE(offset).
  --arm frozen  control: the LSM is frozen, a25 trains on its hard picks.
                Loss L1 + (1 - SSIM).

Data: a25's own recipe (context.ContextTrainDataset with its config: anchor
sampling, misalignment only on the non-anchor source), windows of half-width
W = 6 so that every re-centring keeps 7 slices; the sampling stream continues
a25's (epochs 20, 21, ...). --frac-prob p: a misaligned sample takes, with
probability p, a non-integer offset U(0, --frac-max) instead (same sign;
context.frac_shift / window_frac, the interpolation of the eval-only
misalign_f conditions). The choice has its own generator, so with p = 0 the
data are those of the integer-only runs (EXPERIMENT_LOG 16e). Fixed schedule, last checkpoint: nothing is
selected on validation. Saves runs/<run>/best.pt (a25 format, so
eval_anchor.load reads it; it is the last step, not a selection) and
runs/<run>/lsm.pt (slice_match.load_matcher format).

    python scripts/finetune_e2e.py --arm joint --run e2e_joint_seed0
    python scripts/finetune_e2e.py --arm frozen --run e2e_frozen_seed0
    python scripts/finetune_e2e.py --arm frozen --run e2e_frac_seed0 \
        --frac-prob 0.5
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from context import (ContextTrainDataset, corrupt_window,      # noqa: E402
                     frac_shift, misalign_shift, window, window_frac)
from data import MISALIGN, MISALIGN_MAX_SLICES, read_split     # noqa: E402
from eval_ctx import hybrid_input                              # noqa: E402
from metrics import ssim_loss                                  # noqa: E402
from reliability import load_checkpoint_model                  # noqa: E402
from slice_match import WM, load_matcher, pair_id, pick_offset  # noqa: E402
from train_task2 import autocast                               # noqa: E402

W = 2 * WM        # dataset half-width: room for every re-centring
N_W = 2 * W + 1
EPOCH0 = 20       # a25 used sampling epochs 0..19


class E2ETrainDataset(ContextTrainDataset):
    """ContextTrainDataset.__getitem__ (same random stream) with the offset
    label of the other source (index WM - shift, as in
    slice_match.MatchTrainDataset) and a CE weight (0 for a dropped other
    source). Returns (x, y, target, code, label, weight). frac_prob: see
    the module docstring; the label of a non-integer shift is its nearest
    integer offset."""

    frac_prob = 0.0
    frac_max = float(MISALIGN_MAX_SLICES)

    def __getitem__(self, idx):
        Wd = self.W
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        g = np.random.default_rng([self.seed, self.epoch, idx, 7331])
        stack = self.store.slice_contrasts(idx)
        target = int(rng.integers(0, 3))
        flipped = rng.random() < 0.5
        src = [c for c in range(3) if c != target]
        y = stack[target:target + 1]
        wins = [window(self.store, idx, c, 0, Wd) for c in src]
        u = rng.random()
        k = int(rng.integers(0, 2))
        anchor = int(g.integers(0, 2))
        art = sev = None
        shift, weight = 0, 1.0
        if u < self.p_clean:
            pass
        elif u < self.p_clean + self.p_drop:
            wins[k] = np.zeros_like(wins[k])
            anchor = 1 - k
            weight = 0.0
        else:
            art = self.artifacts[int(rng.integers(0, len(self.artifacts)))]
            sev = float(rng.uniform(self.min_severity, 1.0))
            if art == MISALIGN:
                sign = 1 if rng.random() < 0.5 else -1
                shift, sev = misalign_shift(self.store, idx, src[k], sev,
                                            sign)
                wins[k] = window(self.store, idx, src[k], shift, Wd)
                anchor = 1 - k
                if self.frac_prob > 0:
                    h = np.random.default_rng([self.seed, self.epoch, idx,
                                               4242])
                    if h.random() < self.frac_prob:
                        m = float(h.uniform(0.0, self.frac_max))
                        shift = frac_shift(self.store, idx, m, sign)
                        wins[k] = window_frac(self.store, idx, src[k], shift,
                                              Wd)
                        sev = m / MISALIGN_MAX_SLICES
        self._last = (art, shift)
        if flipped:
            y = y[:, :, ::-1]
            wins = [w[:, :, ::-1] for w in wins]
        if art is not None and art != MISALIGN:
            wins[k] = corrupt_window(np.ascontiguousarray(wins[k]), Wd, art,
                                     sev, rng, [self.seed, self.epoch, idx])
        x = np.ascontiguousarray(np.concatenate(wins, axis=0))
        code = np.zeros(2, dtype=np.float32)
        code[anchor] = 1.0
        label = WM - int(round(shift))
        assert 0 <= label <= 2 * WM, (shift, label)
        return (torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y)),
                target, torch.from_numpy(code), label, weight)


def matcher_inputs(x, anc):
    """Anchor centre slice (B, H, W) and the other source's candidates at
    offsets -WM..WM (B, 2WM+1, H, W) from a (B, 2 N_W, H, W) batch."""
    ar = torch.arange(x.shape[0], device=x.device)
    ref = x[ar, anc * N_W + W]
    cands = torch.stack([x[ar, (1 - anc) * N_W + W + d]
                         for d in range(-WM, WM + 1)], 1)
    return ref, cands


def forward(lsm, a25, x, target, code, joint):
    """Returns (prediction, LSM scores, picked offset)."""
    anc = code.argmax(1).long()
    ref, cands = matcher_inputs(x, anc)
    with torch.set_grad_enabled(joint and torch.is_grad_enabled()):
        with autocast(x.device.type):
            s = lsm(ref, cands, pair_id(target, anc)).float()
    p = s.softmax(1)
    off = pick_offset(p.detach())
    xin = hybrid_input(x, W, N_W, anc, off, WM)
    if joint:
        soft = 0
        for j in range(2 * WM + 1):
            oj = torch.full_like(off, j - WM)
            soft = soft + p[:, j, None, None, None] * hybrid_input(
                x, W, N_W, anc, oj, WM)
        xin = xin + (soft - soft.detach())      # value: hard; gradient: soft
    with autocast(x.device.type):
        pred, _ = a25(xin, target, code)
    return pred.float(), s, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["joint", "frozen"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--a25", default="nafnet32_ctx3_anchor_seed0")
    ap.add_argument("--lsm", default="runs/lsm_seed0/last.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5, help="a25")
    ap.add_argument("--lr-lsm", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--frac-prob", type=float, default=0.0)
    ap.add_argument("--frac-max", type=float, default=float(WM))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train-subjects", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device
    joint = args.arm == "joint"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "train.log", "a", buffering=1)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    ck_a = torch.load(ROOT / "runs" / args.a25 / "best.pt", map_location=dev)
    cfg = copy.deepcopy(ck_a["config"])
    t2 = cfg["task2"]
    assert t2["mode"] == "anchor" and int(t2["context"]) == WM, t2
    a25 = load_checkpoint_model(ck_a).to(dev)
    ck_l = torch.load(ROOT / args.lsm, map_location=dev)
    lsm = load_matcher(ROOT / args.lsm, dev)
    if joint:
        lsm.train()
    else:
        for q in lsm.parameters():
            q.requires_grad_(False)
    a25.train()

    subjects = read_split(ROOT / cfg["data"]["splits_dir"] / "train.txt")
    if args.limit_train_subjects:
        subjects = subjects[:args.limit_train_subjects]
    t0 = time.time()
    ds = E2ETrainDataset(ROOT / cfg["data"]["slices_dir"], subjects,
                         seed=args.seed, p_clean=t2["p_clean"],
                         p_drop=t2["p_drop"], min_severity=t2["min_severity"],
                         artifacts=tuple(t2["artifacts"]), context=W)
    ds.frac_prob, ds.frac_max = args.frac_prob, args.frac_max
    steps_per_epoch = len(ds) // args.batch_size
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    run_cfg = {**vars(args), "W": W, "WM": WM, "epoch0": EPOCH0,
               "a25_config": cfg, "lsm_channels": ck_l["config"]["channels"]}
    log(f"run {args.run} arm {args.arm}: {len(subjects)} train subjects, "
        f"{len(ds)} slices (loaded {time.time()-t0:.0f}s), {total} steps; "
        f"cfg {json.dumps(run_cfg, default=str)}")

    groups = [{"params": list(a25.parameters()), "lr": args.lr}]
    if joint:
        groups.append({"params": list(lsm.parameters()), "lr": args.lr_lsm})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    floor = args.min_lr / args.lr

    def factor(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        q = (step - args.warmup) / max(1, total - args.warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    # clip each net on its own: a large CE gradient on the LSM must not
    # shrink a25's step (the arms would then differ in a25's step size)
    clip_groups = [gr["params"] for gr in groups]
    ssim_w = cfg["loss"]["ssim_weight"]

    def save():
        ca = {"model": a25.state_dict(), "config": {**cfg, "run_name":
              args.run}, "step": step, "e2e": run_cfg}
        torch.save(ca, run_dir / "best.pt")
        cl = {"model": lsm.state_dict(), "config": ck_l["config"],
              "step": step, "e2e": run_cfg}
        torch.save(cl, run_dir / "lsm.pt")

    step, epoch, t_last = 0, 0, time.time()
    run = dict.fromkeys(("l1", "ss", "ce", "hit", "n", "hit_mis", "n_mis",
                         "b"), 0.0)
    while step < total:
        ds.set_epoch(EPOCH0 + epoch)
        gen = torch.Generator().manual_seed(args.seed * 7919 + EPOCH0 + epoch)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        generator=gen, pin_memory=dev == "cuda")
        for x, y, target, code, label, weight in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            target, code = target.to(dev).long(), code.to(dev)
            label, weight = label.to(dev).long(), weight.to(dev).float()
            pred, s, off = forward(lsm, a25, x, target, code, joint)
            l1 = F.l1_loss(pred, y)
            ss = ssim_loss(pred, y)
            ce = (F.cross_entropy(s, label, reduction="none") * weight).sum() \
                / weight.sum().clamp(min=1)
            loss = l1 + ssim_w * ss
            if joint:
                loss = loss + args.ce_weight * ce
            assert torch.isfinite(loss), (step, float(l1), float(ss),
                                          float(ce))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for ps in clip_groups:
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                hit = ((off + WM) == label).float() * weight
                mis = (label != WM).float() * weight
                run["l1"] += float(l1)
                run["ss"] += float(ss)
                run["ce"] += float(ce)
                run["b"] += 1
                run["hit"] += float(hit.sum())
                run["n"] += float(weight.sum())
                run["hit_mis"] += float((hit * mis).sum())
                run["n_mis"] += float(mis.sum())
            if step % 100 == 0 or step <= 3 or step == total:
                b = max(1.0, run["b"])
                log(f"epoch {epoch} step {step}/{total} "
                    f"l1 {run['l1']/b:.4f} ssim_loss {run['ss']/b:.4f} "
                    f"ce {run['ce']/b:.4f} "
                    f"acc {run['hit']/max(1.0, run['n']):.4f} "
                    f"acc_misaligned {run['hit_mis']/max(1.0, run['n_mis']):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time()-t_last)/max(1.0, b):.3f}s/step")
                run = dict.fromkeys(run, 0.0)
                t_last = time.time()
            if step >= total:
                break
        save()
        log(f"epoch {epoch} done, step {step}: saved best.pt (last step) and "
            f"lsm.pt")
        epoch += 1

    # round trip: reload both files and compare on the last batch
    from eval_anchor import load as load_a25
    a2 = load_a25(args.run, dev)
    l2 = load_matcher(run_dir / "lsm.pt", dev)
    a25.eval()
    lsm.eval()
    with torch.no_grad():
        p1, s1, _ = forward(lsm, a25, x, target, code, False)
        p2, s2, _ = forward(l2, a2, x, target, code, False)
    diff = max(float((p1 - p2).abs().max()), float((s1 - s2).abs().max()))
    log(f"checkpoint round-trip: max|diff| = {diff:.2e}")
    assert diff < 1e-3, "checkpoint reload mismatch"
    log(f"SUMMARY run={args.run} arm={args.arm} steps={step} "
        f"total_min={(time.time()-t0)/60:.1f}")


if __name__ == "__main__":
    main()
