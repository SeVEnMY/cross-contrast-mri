"""Exploratory check (12-16): is there room for an edge-based idea?

Validation split only; nothing here is fitted, so test stays untouched.

Check 1 (no network). Cross-contrast edge agreement between the two sources
as a training-free corruption detector. Anatomy, and so edge location and
orientation, is shared across contrasts while intensities are not, so the
scores compare gradients only:
  ngf_s{0,1}  1 - mean squared cosine of the two sources' gradient
              directions (normalised gradient fields, sign-invariant), with
              eps = mean gradient magnitude of each source; s1 = Gaussian
              pre-smoothing sigma 1 px
  gmc_s{0,1}  1 - Pearson correlation of the two gradient magnitudes
  lap_max     single-source baseline, no cross-contrast comparison: the
              larger of the two sources' mean |Laplacian| (high-frequency
              content); AUROC far from 0.5 either way = a one-image cue
Image scores use the source-derived foreground mask (as LOSO does), so they
are computable at deployment. AUROC is clean vs each condition, on the same
items and conditions as eval_uncertainty_full.py, so it compares directly
with the LOSO AUROC in runs/nafnet32_unc_blind_seed0/
eval_uncertainty_full_val.json. Pooled: clean vs all non-drop conditions.

Check 2 (networks). Where does the synthesis error sit? Edge band = the 10%
of evaluation-mask (head_fov) pixels with the largest Sobel gradient
magnitude of the clean target. For the 2D Task 2b blind network and a25
(anchor = the clean source), on an evenly spaced subset of items: the share
of squared error inside the band (0.10 if the error were uniform), PSNR in
and outside the band, per condition. The same items are used in every
condition, so the share of the excess error (condition minus clean) can be
computed from the sums.

    python scripts/edge_check.py --n2 400 --out edge_check_val.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from context import ContextEvalDataset, centre_channels  # noqa: E402
from data import MISALIGN, Task2EvalDataset, _SliceStore, read_split  # noqa
from eval_regres_gate import RegResDataset  # noqa: E402
from reliability import load_checkpoint_model  # noqa: E402

SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
SOBEL_Y = SOBEL_X.t().contiguous()
SCORES = ("ngf_s0", "ngf_s1", "gmc_s0", "gmc_s1", "lap_max")
LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
BAND = 0.10


def src_mask(x, margin=0.3):
    """(B, 2, H, W) -> (B, H, W) union of per-source foreground (copy of
    eval_uncertainty_full.src_mask)."""
    c = torch.cat([x[..., :8, :8].flatten(2), x[..., :8, -8:].flatten(2),
                   x[..., -8:, :8].flatten(2), x[..., -8:, -8:].flatten(2)],
                  dim=2)
    bg = c.median(dim=2).values
    return (x > bg[..., None, None] + margin).any(dim=1)


def mmean(a, mf):
    return (a * mf).flatten(1).sum(1) / mf.flatten(1).sum(1).clamp(min=1)


def mcorr(a, e, mf):
    da = (a - mmean(a, mf)[:, None, None]) * mf
    de = (e - mmean(e, mf)[:, None, None]) * mf
    cov = (da * de).flatten(1).sum(1)
    den = ((da * da).flatten(1).sum(1) * (de * de).flatten(1).sum(1)).sqrt()
    return cov / den.clamp(min=1e-12)


def ranks(s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    return (cs - (cnt - 1) / 2.0)[inv]


def auroc(neg, pos):
    r = ranks(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def gauss(x, sigma=1.0):
    r = int(np.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    b, c, h, w = x.shape
    y = F.pad(x.reshape(b * c, 1, h, w), (r, r, r, r), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    y = F.conv2d(y, k.view(1, 1, -1, 1))
    return y.view(b, c, h, w)


def sobel(x):
    """(B, C, H, W) -> gx, gy of the same shape."""
    b, c, h, w = x.shape
    y = F.pad(x.reshape(b * c, 1, h, w), (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(y, SOBEL_X.view(1, 1, 3, 3)).view(b, c, h, w)
    gy = F.conv2d(y, SOBEL_Y.view(1, 1, 3, 3)).view(b, c, h, w)
    return gx, gy


def edge_scores(x, ms):
    """x (B, 2, H, W) sources, ms (B, H, W) float mask -> {score: (B,)}."""
    out = {}
    for s in (0, 1):
        xs = gauss(x) if s else x
        gx, gy = sobel(xs)
        m2 = gx ** 2 + gy ** 2
        mag = m2.sqrt()
        eps = torch.stack([mmean(mag[:, i], ms) for i in range(2)], 1) \
            .clamp(min=1e-3)                                     # (B, 2)
        dot = gx[:, 0] * gx[:, 1] + gy[:, 0] * gy[:, 1]
        ngf = dot ** 2 / ((m2[:, 0] + eps[:, 0, None, None] ** 2)
                          * (m2[:, 1] + eps[:, 1, None, None] ** 2))
        out[f"ngf_s{s}"] = 1.0 - mmean(ngf, ms)
        out[f"gmc_s{s}"] = 1.0 - mcorr(mag[:, 0], mag[:, 1], ms)
    b, c, h, w = x.shape
    lap = F.conv2d(F.pad(x.reshape(b * c, 1, h, w), (1, 1, 1, 1),
                         mode="replicate"), LAPLACE.view(1, 1, 3, 3))
    lap = lap.view(b, c, h, w).abs()
    out["lap_max"] = torch.stack([mmean(lap[:, i], ms) for i in range(2)],
                                 1).amax(1)
    return out


def check1_conditions(std):
    conds = [("clean", Task2EvalDataset(condition="clean", **std)),
             ("drop", Task2EvalDataset(condition=("rician", 1.0),
                                       action="drop", **std))]
    for lv, sv in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0)):
        conds.append((f"misalign{lv}",
                      Task2EvalDataset(condition=(MISALIGN, sv), **std)))
    for art in ("rician", "motion"):
        for lv, sv in (("mod", 2 / 3), ("sev", 1.0)):
            conds.append((f"{art}/{lv}",
                          Task2EvalDataset(condition=(art, sv), **std)))
    conds += [("ghosting/sev", Task2EvalDataset(condition=("ghosting", 1.0),
                                                **std)),
              ("bias/sev", Task2EvalDataset(condition=("bias", 1.0), **std)),
              ("tp/s3", RegResDataset(condition=("tp", 3), **std)),
              ("tp/s5", RegResDataset(condition=("tp", 5), **std)),
              ("ip0/s5", RegResDataset(condition=("ip0", 5), **std))]
    return conds


@torch.no_grad()
def run_check1(store, n1, bs, nw):
    res, scores = {}, {}
    for name, ds in check1_conditions(dict(store=store, limit_items=n1)):
        t0 = time.time()
        cols = {s: [] for s in SCORES}
        for batch in DataLoader(ds, batch_size=bs, shuffle=False,
                                num_workers=nw):
            x = batch[0].float()
            ms = src_mask(x).float()
            for s, v in edge_scores(x, ms).items():
                cols[s].append(v)
        scores[name] = {s: torch.cat(v).numpy() for s, v in cols.items()}
        print(f"  check1 {name:13s} {len(ds)} items {time.time()-t0:.0f}s",
              flush=True)
    clean = scores["clean"]
    for name, sc in scores.items():
        r = {f"mean_{s}": float(sc[s].mean()) for s in SCORES}
        if name != "clean":
            for s in SCORES:
                r[f"auroc_{s}"] = auroc(clean[s], sc[s])
        res[name] = r
    corrupted = [n for n in scores if n not in ("clean", "drop")]
    res["pooled"] = {f"auroc_{s}": auroc(
        clean[s], np.concatenate([scores[n][s] for n in corrupted]))
        for s in SCORES}
    return res


def band_mask(y, m):
    """y (B, H, W) clean target, m (B, H, W) bool -> top-BAND gradient
    magnitude pixels of y inside m."""
    gx, gy = sobel(y[:, None])
    mag = (gx ** 2 + gy ** 2).sqrt()[:, 0]
    out = torch.zeros_like(m)
    for b in range(y.shape[0]):
        v = mag[b][m[b]]
        if v.numel() < 100:
            continue
        thr = torch.quantile(v, 1.0 - BAND)
        out[b] = m[b] & (mag[b] >= thr)
    return out


CHECK2 = (("clean", "clean"), ("misalign2", (MISALIGN, 2 / 3)),
          ("rician/sev", ("rician", 1.0)), ("motion/sev", ("motion", 1.0)),
          ("ghosting/sev", ("ghosting", 1.0)), ("bias/sev", ("bias", 1.0)))


@torch.no_grad()
def run_check2(store, nets, n2, bs, nw, bench=False):
    blind, a25 = nets
    W = 3
    cc = centre_channels(W)
    res = {}
    for name, cond in CHECK2:
        ds = ContextEvalDataset(store=store, condition=cond, context=W,
                                limit_items=n2)
        t0 = time.time()
        acc = {a: np.zeros(4) for a in ("blind", "a25")}
        nit = 0
        for x, y, target, mask, r, k in DataLoader(
                ds, batch_size=bs, shuffle=False, num_workers=nw):
            n = x.shape[0]
            ar = torch.arange(n)
            y = y[:, 0].float()
            m = mask[:, 0] > 0.5
            valid = m.flatten(1).sum(1) >= 100
            band = band_mask(y, m)
            a_good = torch.zeros_like(r)
            a_good[ar, 1 - k.long()] = 1.0
            preds = {"blind": blind(x[:, cc].float(), target)[0],
                     "a25": a25(x.float(), target, a_good)[0]}
            for a, p in preds.items():
                e2 = (p.float()[:, 0] - y) ** 2
                e2 = e2 * valid[:, None, None]
                acc[a] += np.array([
                    float((e2 * band).sum()), float((e2 * m).sum()),
                    float((band & valid[:, None, None]).sum()),
                    float((m & valid[:, None, None]).sum())])
            nit += n
            if bench:
                print(f"  bench: {n} items {time.time()-t0:.1f}s", flush=True)
                return None
        out = {}
        for a, (sb, sa, nb, na) in acc.items():
            mse_b, mse_r = sb / nb, (sa - sb) / (na - nb)
            out[a] = {"sum_band": sb, "sum_all": sa, "n_band": nb,
                      "n_all": na, "share": sb / sa,
                      "psnr_band": 10 * np.log10(64.0 / mse_b),
                      "psnr_rest": 10 * np.log10(64.0 / mse_r),
                      "psnr_all": 10 * np.log10(64.0 / (sa / na))}
        res[name] = out
        print(f"  check2 {name:13s} {nit} items {time.time()-t0:.0f}s  "
              + "  ".join(f"{a} share {o['share']:.3f} band/rest "
                          f"{o['psnr_band']:.2f}/{o['psnr_rest']:.2f}"
                          for a, o in out.items()), flush=True)
    for name in res:
        if name == "clean":
            continue
        for a in ("blind", "a25"):
            c, o = res["clean"][a], res[name][a]
            dall = o["sum_all"] - c["sum_all"]
            o["excess_share"] = (o["sum_band"] - c["sum_band"]) / dall \
                if dall > 0 else float("nan")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slices", default=str(ROOT / "data/slices"))
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--blind", default="nafnet32_task2b_blind_seed0")
    p.add_argument("--a25", default="nafnet32_ctx3_anchor_seed0")
    p.add_argument("--n1", type=int, default=0, help="items per condition, "
                   "check 1 (0 = all, as in eval_uncertainty_full)")
    p.add_argument("--n2", type=int, default=400,
                   help="items per condition, check 2")
    p.add_argument("--skip1", action="store_true")
    p.add_argument("--skip2", action="store_true")
    p.add_argument("--bench", action="store_true",
                   help="time one check-2 batch and exit")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--split-file", default=str(ROOT / "splits/val.txt"))
    p.add_argument("--max-subjects", type=int, default=0,
                   help="first N subjects only (smoke tests)")
    p.add_argument("--out", default="edge_check_val.json")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    subjects = read_split(args.split_file)
    if args.max_subjects:
        subjects = subjects[:args.max_subjects]
    t0 = time.time()
    store = _SliceStore(args.slices, subjects)
    print(f"store: {len(subjects)} val subjects, {len(store)} slices, "
          f"{time.time()-t0:.0f}s", flush=True)
    nets = []
    for run in (args.blind, args.a25):
        ck = torch.load(Path(args.runs) / run / "best.pt", map_location="cpu")
        nets.append(load_checkpoint_model(ck).eval())
        print(f"loaded {run}: mode {nets[-1].mode}", flush=True)
    assert nets[0].mode == "blind" and nets[1].mode == "anchor"
    if args.bench:
        run_check2(store, nets, args.bs, args.bs, 0, bench=True)
        return
    out = {"split": "val", "n_subjects": len(subjects), "band": BAND,
           "n1": args.n1, "n2": args.n2, "blind": args.blind,
           "a25": args.a25}
    if not args.skip2:
        out["check2"] = run_check2(store, nets, args.n2, args.bs,
                                   args.workers)
        Path(args.out).write_text(json.dumps(out, indent=1))
    if not args.skip1:
        out["check1"] = run_check1(store, args.n1, 32, args.workers)
        Path(args.out).write_text(json.dumps(out, indent=1))
        print("\nCHECK 1  AUROC clean vs condition")
        print(f"  {'condition':13s} " + " ".join(f"{s:>7s}" for s in SCORES))
        for name, r in out["check1"].items():
            if name == "clean":
                continue
            print(f"  {name:13s} " + " ".join(
                f"{r.get('auroc_' + s, float('nan')):7.3f}" for s in SCORES))
    print(f"done, {time.time()-t0:.0f}s; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
