"""Conclusive evaluation of the output-uncertainty probe (blind model).

Deployment-valid questions, on the full validation split:

1. Detection without a clean reference. Does an image-level score separate
   clean from corrupted inputs (unpaired AUROC: all clean items vs all
   corrupted items), and does it rank images by their actual error
   (Spearman rho, within each condition and pooled over all of them)?
2. Is the learned scale better than training-free baselines computed with
   the same blind network?
     loso  leave-one-source-out disagreement |f(x_a, 0) - f(0, x_b)|
           (the network was trained with dropped, zero-filled sources)
     tta   flip test-time-augmentation disagreement |f(x) - flip f(flip x)|
3. Calibration. One global factor c (Laplace MLE: mean |err|/b), fitted on
   the CLEAN inputs of the first half of the subjects, applied to the second
   half: does the nominal 90% interval |err| <= c * b * ln(10) keep ~90%
   coverage under each corruption?

Image-level detection scores use only a source-derived foreground mask, so
they are computable at deployment. Error-tracking metrics (pixel correlation,
share of error in the top-10% most uncertain pixels, calibration) use the
evaluation mask (head_fov), which needs the target.

    python eval_uncertainty_full.py --run nafnet32_unc_blind_seed0
    python eval_uncertainty_full.py --split test \
        --fit-from runs/nafnet32_unc_blind_seed0/eval_uncertainty_full_val.json

With --fit-from, the calibration factor comes from that (validation) result
and every subject of --split is an evaluation subject. A random sample of
evaluation-mask pixels (|err|, b, tta, loso, second-half flag) is saved for
calib_analysis.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import MISALIGN, Task2EvalDataset, _SliceStore, read_split
from finetune_regres import RegResEval
from finetune_uncertainty import UncNet
from reliability import build_task2_model
from train_task2 import autocast

ROOT = Path(__file__).parent
LN10 = float(np.log(10.0))
NBINS, LO, HI = 600, -4.0, 2.0          # histogram of log10(|err| / b)
EDGES = np.linspace(LO, HI, NBINS + 1)
SCORES = ("b", "loso", "tta")


def src_mask(x, margin=0.3):
    """(B, 2, H, W) sources -> (B, H, W) union of per-source foreground,
    same rule as data.brain_mask (corner median + margin)."""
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


def top_share(a, e, m, frac=0.1):
    af = torch.where(m, a, torch.full_like(a, -1e9)).flatten(1)
    ef = (e * m.float()).flatten(1)
    cs = ef.gather(1, af.argsort(dim=1, descending=True)).cumsum(1)
    k = (frac * m.flatten(1).sum(1).float()).long().clamp(min=1)
    return cs.gather(1, (k - 1)[:, None])[:, 0] / ef.sum(1).clamp(min=1e-9)


def ranks(s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    return (cs - (cnt - 1) / 2.0)[inv]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def auroc(neg, pos):
    r = ranks(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def coverage(hist_row, c):
    """Share of pixels with |err| <= c * b * ln(10), from the log-ratio
    histogram (linear interpolation inside the bin)."""
    tot = hist_row.sum()
    if tot == 0:
        return float("nan")
    t = np.log10(c * LN10)
    k = int(np.clip(np.searchsorted(EDGES, t) - 1, 0, NBINS - 1))
    below = hist_row[:k].sum() + (t - EDGES[k]) / (EDGES[1] - EDGES[0]) \
        * hist_row[k]
    return float(min(1.0, below / tot))


@torch.no_grad()
def run_condition(model, ds, subj, half, dev, bs, nw, npix=768):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
    cols = {}
    hist = torch.zeros(2, NBINS, device=dev)
    rsum = torch.zeros(2, device=dev)
    rn = torch.zeros(2, device=dev)
    b_edges = torch.logspace(-3, 1, 21, device=dev)
    calib = torch.zeros(3, 20, device=dev)    # second half: sum b, sum err, n
    gen = torch.Generator(device=dev).manual_seed(0)
    pix = []
    off = 0
    for x, y, target, mask, _ in dl:
        n = x.shape[0]
        sb = torch.as_tensor(subj[off:off + n], device=dev)
        off += n
        x, y, target = x.to(dev), y.to(dev)[:, 0], target.to(dev)
        m = mask.to(dev)[:, 0].float() > 0.5
        xa = torch.stack([x[:, 0], torch.zeros_like(x[:, 1])], 1)
        xb = torch.stack([torch.zeros_like(x[:, 0]), x[:, 1]], 1)
        with autocast(dev):
            pred, s = model(x, target)
            pa, _ = model(xa, target)
            pb, _ = model(xb, target)
            pf, _ = model(x.flip(-1), target)
        pred, b = pred.float()[:, 0], s.float().exp()[:, 0]
        maps = {"b": b,
                "loso": (pa.float() - pb.float()).abs()[:, 0],
                "tta": (pred - pf.float()[:, 0].flip(-1)).abs()}
        e = (pred - y).abs()
        valid = m.flatten(1).sum(1) >= 100
        mf, ms = m.float(), src_mask(x).float()
        vals = {"psnr": 10 * torch.log10(
                    64.0 / mmean((pred - y) ** 2, mf).clamp(min=1e-12)),
                "err": mmean(e, mf), "b_eval": mmean(b, mf), "subj": sb}
        for nm, mp in maps.items():
            vals[f"s_{nm}"] = mmean(mp, ms)
            vals[f"pr_{nm}"] = mcorr(mp, e, mf)
            vals[f"top_{nm}"] = top_share(mp, e, m)
        for k, v in vals.items():
            cols.setdefault(k, []).append(v[valid].float().cpu())
        mv = m & valid[:, None, None]
        idx_all = mv.nonzero(as_tuple=False)
        if len(idx_all):
            pick = torch.randint(0, len(idx_all), (npix,), generator=gen,
                                 device=dev)
            bi, hi, wi = idx_all[pick].T
            pix.append(torch.stack(
                [e[bi, hi, wi], b[bi, hi, wi], maps["tta"][bi, hi, wi],
                 maps["loso"][bi, hi, wi], (sb[bi] >= half).float()],
                1).float().cpu())
        for h in (0, 1):
            sel = mv & ((sb >= half) == bool(h))[:, None, None]
            ratio = e[sel] / b[sel]
            if ratio.numel():
                hist[h] += torch.histc(
                    torch.log10(ratio.clamp(min=10 ** LO)).clamp(max=HI - 1e-3),
                    bins=NBINS, min=LO, max=HI)
                rsum[h] += ratio.sum()
                rn[h] += ratio.numel()
        selb = mv & (sb >= half)[:, None, None]
        bb, eb = b[selb], e[selb]
        idx = (torch.bucketize(bb, b_edges) - 1).clamp(0, 19)
        calib[0].index_add_(0, idx, bb)
        calib[1].index_add_(0, idx, eb)
        calib[2].index_add_(0, idx, torch.ones_like(bb))
    out = {k: torch.cat(v).numpy() for k, v in cols.items()}
    return (out, hist.cpu().numpy(), rsum.cpu().numpy(), rn.cpu().numpy(),
            calib.cpu().numpy(), torch.cat(pix).numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="nafnet32_unc_blind_seed0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--fit-from", default=None,
                   help="JSON of a validation run: take the calibration "
                        "factor from it instead of fitting on this split")
    p.add_argument("--subjects", type=int, default=None, help="None = all")
    p.add_argument("--limit-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    torch.backends.cudnn.benchmark = True

    run_dir = ROOT / "runs" / args.run
    ck = torch.load(run_dir / "best.pt", map_location=dev)
    base = build_task2_model(ck["config"])
    base.load_state_dict(ck["base"])
    model = UncNet(base)
    model.head.load_state_dict(ck["head"])
    model = model.to(dev).eval()
    assert model.mode == "blind", model.mode

    subjects = read_split(ROOT / f"splits/{args.split}.txt")
    if args.subjects:
        subjects = subjects[:args.subjects]
    t0 = time.time()
    store = _SliceStore(ROOT / "data/slices", subjects)
    fitted = json.loads(Path(args.fit_from).read_text())["pooled"] \
        if args.fit_from else None
    half = 0 if fitted else len(subjects) // 2
    std = dict(store=store, limit_items=args.limit_items)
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
              ("tp/s3", RegResEval(condition=("tp", 3), **std)),
              ("tp/s5", RegResEval(condition=("tp", 5), **std)),
              ("ip0/s5", RegResEval(condition=("ip0", 5), **std))]
    print(f"uncertainty eval {args.run}: {len(subjects)} {args.split} "
          f"subjects (calibration " + (f"from {args.fit_from}" if fitted else
          f"fit on first {half}") + f"), store {time.time()-t0:.0f}s",
          flush=True)

    raw, hists, rsums, rns, calibs, pixs = {}, {}, {}, {}, {}, {}
    for name, ds in conds:
        subj = np.array([store.index[i][0] for i, _ in ds.items])
        o, h, rs, rn, cb, px = run_condition(model, ds, subj, half, dev,
                                             args.batch_size, args.num_workers)
        pixs[name] = px
        raw[name], hists[name], rsums[name], rns[name], calibs[name] = \
            o, h, rs, rn, cb
        print(f"  {name:13s} n {len(o['err'])} psnr {o['psnr'].mean():.3f} "
              f"err {o['err'].mean():.4f} b {o['b_eval'].mean():.4f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    clean = raw["clean"]
    if fitted:
        c_clean, c_all = float(fitted["c_clean"]), float(fitted["c_all"])
    else:
        c_clean = float(rsums["clean"][0] / rns["clean"][0])
        c_all = float(sum(rsums[k][0] for k in raw)
                      / sum(rns[k][0] for k in raw))
    summ = {}
    for name, o in raw.items():
        r = {"n": int(len(o["err"])), "psnr": float(o["psnr"].mean()),
             "err": float(o["err"].mean()), "b": float(o["b_eval"].mean())}
        for sc in SCORES:
            r[f"rho_{sc}"] = spearman(o[f"s_{sc}"], o["err"])
            r[f"pr_{sc}"] = float(o[f"pr_{sc}"].mean())
            r[f"top_{sc}"] = float(o[f"top_{sc}"].mean())
            if name != "clean":
                r[f"auroc_{sc}"] = auroc(clean[f"s_{sc}"], o[f"s_{sc}"])
                if len(o[f"s_{sc}"]) == len(clean[f"s_{sc}"]):
                    r[f"paired_{sc}"] = float(
                        (o[f"s_{sc}"] > clean[f"s_{sc}"]).mean())
        cb = calibs[name]
        r["calib_ratio_cclean"] = float(c_clean * cb[0].sum()
                                        / max(cb[1].sum(), 1e-9))
        r["c_needed_halfB"] = float(rsums[name][1] / max(rns[name][1], 1))
        r["cov90_cclean"] = coverage(hists[name][1], c_clean)
        r["cov90_call"] = coverage(hists[name][1], c_all)
        r["calib_bins_halfB"] = [
            [float(cb[0, i] / cb[2, i]), float(cb[1, i] / cb[2, i]),
             int(cb[2, i])] for i in range(20) if cb[2, i] > 0]
        summ[name] = r

    pooled = {k: np.concatenate([raw[n][k] for n in raw])
              for k in ("err", "s_b", "s_loso", "s_tta")}
    corrupted = [n for n in raw if n not in ("clean", "drop")]
    pool = {"c_clean": c_clean, "c_all": c_all}
    for sc in SCORES:
        pool[f"rho_{sc}"] = spearman(pooled[f"s_{sc}"], pooled["err"])
        pool[f"auroc_{sc}"] = auroc(
            clean[f"s_{sc}"], np.concatenate([raw[n][f"s_{sc}"]
                                              for n in corrupted]))

    print(f"\nglobal scale: c_clean {c_clean:.3f} (fit on clean, first half),"
          f" c_all {c_all:.3f}")
    print("\nDETECTION (image score, source-derived mask). AUROC = clean vs "
          "this condition, unpaired; rho = Spearman(score, image error)")
    print(f"  {'condition':13s} {'psnr':>6s} | {'AUROC b':>7s} {'loso':>6s} "
          f"{'tta':>6s} | {'rho b':>6s} {'loso':>6s} {'tta':>6s} | paired_b")
    for name, r in summ.items():
        print(f"  {name:13s} {r['psnr']:6.2f} | "
              + " ".join(f"{r.get(f'auroc_{s}', float('nan')):6.3f}"
                         for s in SCORES)
              + " | " + " ".join(f"{r[f'rho_{s}']:6.3f}" for s in SCORES)
              + f" | {r.get('paired_b', float('nan')):.3f}")
    print(f"  {'POOLED':13s} {'':6s} | "
          + " ".join(f"{pool[f'auroc_{s}']:6.3f}" for s in SCORES) + " | "
          + " ".join(f"{pool[f'rho_{s}']:6.3f}" for s in SCORES)
          + "   (AUROC: clean vs all non-drop corruptions)")
    print("\nLOCALISATION (evaluation mask): pixel corr with |err|; share of "
          "total |err| in the 10% most uncertain pixels (chance 0.10)")
    print(f"  {'condition':13s} | {'corr b':>6s} {'loso':>6s} {'tta':>6s} | "
          f"{'top b':>6s} {'loso':>6s} {'tta':>6s}")
    for name, r in summ.items():
        print(f"  {name:13s} | "
              + " ".join(f"{r[f'pr_{s}']:6.3f}" for s in SCORES) + " | "
              + " ".join(f"{r[f'top_{s}']:6.3f}" for s in SCORES))
    print("\nCALIBRATION (second half of subjects). ratio = c_clean*sum(b) / "
          "sum|err| (1 = calibrated); cov90 = coverage of the nominal 90% "
          "interval; c_needed = factor that would be calibrated here")
    print(f"  {'condition':13s} {'ratio':>6s} {'cov90':>6s} {'cov90_all':>9s}"
          f" {'c_needed':>8s}")
    for name, r in summ.items():
        print(f"  {name:13s} {r['calib_ratio_cclean']:6.3f} "
              f"{r['cov90_cclean']:6.3f} {r['cov90_call']:9.3f} "
              f"{r['c_needed_halfB']:8.3f}")

    out = run_dir / f"eval_uncertainty_full_{args.split}.json"
    out.write_text(json.dumps({"run": args.run, "split": args.split,
                               "fit_from": args.fit_from,
                               "n_subjects": len(subjects),
                               "pooled": pool, "conditions": summ}, indent=1))
    np.savez_compressed(run_dir / f"eval_uncertainty_full_items_{args.split}.npz",
                        **{f"{n}__{k}": v for n, o in raw.items()
                           for k, v in o.items()})
    np.savez_compressed(run_dir / f"eval_uncertainty_full_pix_{args.split}.npz",
                        **{f"{n}__pix": v for n, v in pixs.items()})
    print(f"\n-> {out}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
