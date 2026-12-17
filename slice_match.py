"""Learned slice matcher (LSM): pick the other source's slice that matches
the anchor's centre slice, as a learned replacement for the NMI search of
the hybrid (eval_ctx.py, MI re-selection then the 2.5D anchor net a25).

The matcher scores each candidate slice of the other source's window
(offsets -WM..WM, WM = MISALIGN_MAX_SLICES = 3) against the anchor's centre
slice. Each (anchor, candidate) pair goes through the same small CNN at
half resolution, with the ordered contrast pair (anchor contrast, other
contrast; 6 kinds) as one-hot input channels; a softmax over the 7 scores
is trained with cross-entropy on the true offset (-shift for a misaligned
other source, 0 otherwise). Dropped items (other source all zero) are left
out of the loss.

Training samples follow context.ContextTrainDataset (W = 3, the a25 stream:
anchor code, misalignment only on the non-anchor source, artifacts on
either source) with misalignment drawn more often among the corrupted
items (--misalign-weight: copies of "misalign" in the artifact list).
Fixed schedule, last checkpoint: nothing is selected on validation.

    python slice_match.py --run lsm_seed0 --steps 6000 --batch-size 32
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

from context import ContextTrainDataset, corrupt_window, misalign_shift, window
from data import ARTIFACTS, MISALIGN, MISALIGN_MAX_SLICES, read_split

ROOT = Path(__file__).parent
WM = MISALIGN_MAX_SLICES
SRC = torch.tensor([[1, 2], [0, 2], [0, 1]])    # source contrasts per target


def pair_id(target, anchor):
    """Ordered (anchor contrast a, other contrast o) pair, a != o, as 0..5:
    a * 2 + (o - (o > a)). target, anchor: (B,) long tensors."""
    src = SRC.to(target.device)[target]                     # (B, 2)
    ar = torch.arange(len(target), device=target.device)
    a, o = src[ar, anchor], src[ar, 1 - anchor]
    return a * 2 + o - (o > a).long()


class SliceMatcher(nn.Module):
    """Pairwise scorer: (ref (B,H,W), cands (B,C,H,W), pair (B,)) -> (B,C)."""

    def __init__(self, ch=(32, 64, 96, 128, 128), n_pairs=6, pool=2):
        super().__init__()
        self.pool, self.n_pairs = pool, n_pairs
        layers = [nn.Conv2d(2 + n_pairs, ch[0], 3, padding=1), nn.GELU()]
        for c_in, c_out in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1),
                       nn.GroupNorm(8, c_out), nn.GELU(),
                       nn.Conv2d(c_out, c_out, 3, padding=1), nn.GELU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(ch[-1], 64), nn.GELU(),
                                  nn.Linear(64, 1))

    def forward(self, ref, cands, pair):
        B, C, H, W = cands.shape
        x = torch.stack([ref[:, None].expand(B, C, H, W), cands], 2)
        x = x.flatten(0, 1)                                 # (B*C, 2, H, W)
        if self.pool > 1:
            x = F.avg_pool2d(x, self.pool)
        oh = F.one_hot(pair, self.n_pairs).to(x.dtype)      # (B, 6)
        oh = oh[:, None, :, None, None].expand(B, C, self.n_pairs,
                                               *x.shape[-2:]).flatten(0, 1)
        f = self.body(torch.cat([x, oh], 1)).mean((-1, -2))
        return self.head(f).view(B, C)


class MatchTrainDataset(ContextTrainDataset):
    """ContextTrainDataset's sampling (same random stream for a given
    artifact list), returning the matcher's inputs: anchor centre slice
    (H, W), the other source's 2W+1 window (with W = WM), the contrast
    pair, the label (index of the true slice, WM - shift) and a weight
    (0 for a dropped other source)."""

    def __getitem__(self, idx):
        W = self.W
        assert W == WM, W
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        g = np.random.default_rng([self.seed, self.epoch, idx, 7331])
        target = int(rng.integers(0, 3))
        flipped = rng.random() < 0.5
        src = [c for c in range(3) if c != target]
        wins = [window(self.store, idx, c, 0, W) for c in src]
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
                wins[k] = window(self.store, idx, src[k], shift, W)
                anchor = 1 - k
        if flipped:
            wins = [w[:, :, ::-1] for w in wins]
        if art is not None and art != MISALIGN:
            wins[k] = corrupt_window(np.ascontiguousarray(wins[k]), W, art,
                                     sev, rng, [self.seed, self.epoch, idx])
        ref = np.ascontiguousarray(wins[anchor][W])
        cands = np.ascontiguousarray(wins[1 - anchor])
        label = W - shift
        assert 0 <= label <= 2 * W, (shift, label)
        return (torch.from_numpy(ref), torch.from_numpy(cands), target,
                anchor, label, weight)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="lsm_seed0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--misalign-weight", type=int, default=4,
                   help="copies of 'misalign' among the artifact families")
    p.add_argument("--p-clean", type=float, default=0.2)
    p.add_argument("--p-drop", type=float, default=0.15)
    p.add_argument("--min-severity", type=float, default=0.05)
    p.add_argument("--slices-dir", default="data/slices")
    p.add_argument("--limit-train-subjects", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--width", type=int, default=0,
                   help="0: default channels; else a narrow net (smoke tests)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True

    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "train.log", "a", buffering=1)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    subjects = read_split(ROOT / "splits/train.txt")
    if args.limit_train_subjects:
        subjects = subjects[:args.limit_train_subjects]
    arts = tuple(a for a in ARTIFACTS) + (MISALIGN,) * args.misalign_weight
    t0 = time.time()
    ds = MatchTrainDataset(ROOT / args.slices_dir, subjects, seed=args.seed,
                           p_clean=args.p_clean, p_drop=args.p_drop,
                           min_severity=args.min_severity, artifacts=arts,
                           context=WM)
    ch = (32, 64, 96, 128, 128) if not args.width else \
        tuple([args.width] * 5)
    model = SliceMatcher(ch=ch).to(dev)
    cfg = {**vars(args), "artifacts": arts, "channels": ch, "WM": WM}
    log(f"run {args.run}: {len(subjects)} train subjects, {len(ds)} slices, "
        f"loaded {time.time()-t0:.0f}s; "
        f"{sum(q.numel() for q in model.parameters())/1e6:.3f}M params; "
        f"cfg {json.dumps(cfg, default=str)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        q = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    amp = dev == "cuda"
    step, epoch = 0, 0
    run = {"loss": 0.0, "hit": 0.0, "hit_mis": 0.0, "n": 0.0, "n_mis": 0.0}
    t_last = time.time()
    while step < args.steps:
        ds.set_epoch(epoch)
        gen = torch.Generator().manual_seed(args.seed * 7919 + epoch)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        generator=gen, pin_memory=dev == "cuda")
        model.train()
        for ref, cands, target, anchor, label, weight in dl:
            ref, cands = ref.to(dev), cands.to(dev)
            target, anchor = target.to(dev).long(), anchor.to(dev).long()
            label, weight = label.to(dev).long(), weight.to(dev).float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                s = model(ref, cands, pair_id(target, anchor))
            ce = F.cross_entropy(s.float(), label, reduction="none")
            loss = (ce * weight).sum() / weight.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                hit = (s.argmax(1) == label).float() * weight
                mis = (label != WM).float() * weight
                run["loss"] += float(loss) * float(weight.sum())
                run["hit"] += float(hit.sum())
                run["n"] += float(weight.sum())
                run["hit_mis"] += float((hit * mis).sum())
                run["n_mis"] += float(mis.sum())
            if step % 100 == 0 or step <= 3 or step == args.steps:
                n = max(1.0, run["n"])
                log(f"epoch {epoch} step {step}/{args.steps} "
                    f"loss {run['loss']/n:.4f} acc {run['hit']/n:.4f} "
                    f"acc_misaligned {run['hit_mis']/max(1.0, run['n_mis']):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time()-t_last)/min(step, 100):.3f}s/step")
                run = {k: 0.0 for k in run}
                t_last = time.time()
            if step >= args.steps:
                break
        epoch += 1
    ck = {"model": model.state_dict(), "config": cfg, "step": step,
          "epochs_started": epoch}
    torch.save(ck, run_dir / "last.pt")
    log(f"SUMMARY run={args.run} steps={step} epochs_started={epoch} "
        f"total_min={(time.time()-t0)/60:.1f} -> {run_dir/'last.pt'}")


TIE = 1e-6


def pick_offset(prob, tiebreak=True, tie=TIE):
    """Offset (-WM..WM) picked from the matcher's softmax (B, 2WM+1).
    tiebreak: offset 0 when its probability is within tie of the
    maximum. Identical candidates (window positions clamped at the stack
    edge) always tie and argmax would take the first, -WM
    (EXPERIMENT_LOG 16-16c)."""
    off = prob.argmax(1).long() - WM
    if tiebreak:
        t = (prob.max(1).values - prob[:, WM]) <= tie
        off = torch.where(t, torch.zeros_like(off), off)
    return off


def load_matcher(path, dev):
    ck = torch.load(path, map_location=dev)
    m = SliceMatcher(ch=tuple(ck["config"]["channels"])).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval()


if __name__ == "__main__":
    main()
