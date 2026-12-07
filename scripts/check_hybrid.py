"""Checks before the hybrid eval (eval_ctx.py --hybrid).

1. dataset: ContextEvalDataset(context=6, seed_context=3) has the central 7
   slices of ContextEvalDataset(context=3) bit for bit (first --items items of
   every condition, split --split).
2. --compare RUN_JSON OLD_JSON: per-item agreement of a short --hybrid run
   with the old full run on the shared prefix of items (blind, a25_good,
   a25_bad, mi_good, mi_bad, loso, mi_pick), and the hybrid's own
   consistency: where the MI pick is 0, a25h_good equals a25_good.

    python scripts/check_hybrid.py --split val --items 40
    python scripts/check_hybrid.py --compare runs/ctx_val_hybsmoke.json \
        runs/ctx_val_seed0.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_dataset(split, n_items):
    from context import FRAC, ContextEvalDataset
    from data import MISALIGN, _SliceStore, read_split
    subjects = read_split(ROOT / f"splits/{split}.txt")[:2]
    store = _SliceStore(ROOT / "data/slices", subjects)
    conds = [("clean", "clean")]
    conds += [(f"misalign{l}", (MISALIGN, s))
              for l, s in (("1", 1 / 3), ("2", 2 / 3), ("3", 1.0))]
    conds += [(f"{a}/{l}", (a, s)) for a in
              ("rician", "motion", "bias", "ghosting")
              for l, s in (("sev", 1.0), ("mod", 2 / 3))]
    conds += [(f"misalign_f{int(o * 10):02d}", (FRAC, o))
              for o in (0.5, 1.5, 2.5)]
    W, Wd = 3, 6
    idx = [d for s in range(2) for d in range(s * 13 + 3, s * 13 + 10)]
    bad = 0
    for name, cond in conds:
        a = ContextEvalDataset(store=store, condition=cond, context=W,
                               return_shift=True)
        b = ContextEvalDataset(store=store, condition=cond, context=Wd,
                               return_shift=True, seed_context=W)
        n = min(n_items, len(a))
        worst = 0.0
        for j in range(0, len(a), max(1, len(a) // n)):
            xa, *ra = a[j]
            xb, *rb = b[j]
            d = float((xa - xb[idx]).abs().max())
            worst = max(worst, d)
            same = all(np.array_equal(np.asarray(u), np.asarray(v))
                       for u, v in zip(ra, rb))
            if d != 0.0 or not same:
                bad += 1
        print(f"  {name:13s} items {len(a):5d}  max|centre7 diff| {worst:.1e}")
    print("dataset check:", "OK" if bad == 0 else f"{bad} MISMATCHES")
    return bad == 0


def compare(new_js, old_js):
    zn = np.load(Path(new_js).with_suffix(".npz"))
    zo = np.load(Path(old_js).with_suffix(".npz"))
    names = json.loads(Path(new_js).read_text())["conditions"]
    keys = ["psnr_blind", "psnr_a25_good", "psnr_a25_bad", "psnr_mi_good",
            "psnr_mi_bad", "loso", "mi_pick"]
    ok = True
    for name in names:
        c = name.replace("/", "_")
        n = len(zn[f"{c}|psnr_blind"])
        row = []
        for k in keys:
            a, b = zn[f"{c}|{k}"], zo[f"{c}|{k}"][:n]
            d = float(np.abs(a - b).max())
            tol = 0.0 if k == "mi_pick" else 0.05
            ok &= d <= tol
            row.append(f"{k.replace('psnr_', '')} {d:.3f}")
        pick0 = zn[f"{c}|mi_pick"] == 0
        dh = float(np.abs(zn[f"{c}|psnr_a25h_good"][pick0]
                          - zn[f"{c}|psnr_a25_good"][pick0]).max()) \
            if pick0.any() else 0.0
        ok &= dh <= 0.05
        print(f"  {name:13s} n {n:5d}  max|new-old|: " + ", ".join(row)
              + f";  pick 0 -> a25h_good vs a25_good {dh:.3f}")
    print("compare:", "OK" if ok else "MISMATCH (tolerance 0.05 dB; "
          "autocast noise is ~1e-3)")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--items", type=int, default=40)
    p.add_argument("--compare", nargs=2, metavar=("NEW_JSON", "OLD_JSON"))
    args = p.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)
    sys.exit(0 if check_dataset(args.split, args.items) else 1)
