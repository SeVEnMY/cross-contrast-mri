"""Interval calibration of three uncertainty maps on equal terms (CPU only).

Inputs: pixel samples saved by eval_uncertainty_full.py
(runs/<run>/eval_uncertainty_full_pix_<split>.npz; per condition an
(N, 5) array: |err|, b, tta, loso, second-half flag).

For each map m in {b (learned Laplace scale), tta, loso} the predicted
Laplace scale is s = c * (m + delta). delta is chosen from a small grid of
quantiles of m and c by maximum likelihood, both on CLEAN pixels of the
fitting set only:
  val report   fit on val first-half clean, evaluate val second half
  test report  fit on all val clean, evaluate all test subjects
Per condition: coverage of the nominal 90% interval |err| <= s ln 10,
mean Laplace NLL (proper score; lower is better) and mean interval
half-width s ln 10 (coverage alone can be bought with wide intervals).

    python calib_analysis.py [--run nafnet32_unc_blind_seed0]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
MAPS = {"b": 1, "tta": 2, "loso": 3}
LN10 = float(np.log(10.0))


def load(run, split):
    p = ROOT / "runs" / run / f"eval_uncertainty_full_pix_{split}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def fit(e, m):
    best = None
    qs = [0.0] + [float(np.quantile(m, q)) for q in (0.01, 0.05, 0.1, 0.25,
                                                       0.5)]
    for d in qs:
        s0 = np.maximum(m + d, 1e-6)
        c = float(np.mean(e / s0))
        s = c * s0
        nll = float(np.mean(np.log(2 * s) + e / s))
        if best is None or nll < best[2]:
            best = (d, c, nll)
    return best[0], best[1]


def score(e, m, d, c):
    s = c * np.maximum(m + d, 1e-6)
    return {"cov90": float(np.mean(e <= s * LN10)),
            "nll": float(np.mean(np.log(2 * s) + e / s)),
            "width": float(np.mean(s) * LN10),
            "err": float(np.mean(e)), "n": int(len(e))}


def report(title, fit_pix, eval_sets):
    print(f"\n{title}")
    params = {}
    for name, col in MAPS.items():
        d, c = fit(fit_pix[:, 0], fit_pix[:, col])
        params[name] = (d, c)
        print(f"  {name:4s} fit: delta {d:.4f}  c {c:.3f}")
    print(f"  {'condition':13s} | " + " | ".join(
        f"{n:>4s} cov90   nll  width" for n in MAPS))
    out = {"params": {k: {"delta": v[0], "c": v[1]}
                      for k, v in params.items()}, "conditions": {}}
    for cond, pix in eval_sets.items():
        row = {n: score(pix[:, 0], pix[:, col], *params[n])
               for n, col in MAPS.items()}
        out["conditions"][cond] = row
        print(f"  {cond:13s} | " + " | ".join(
            f"     {row[n]['cov90']:.3f} {row[n]['nll']:6.3f} "
            f"{row[n]['width']:.3f}" for n in MAPS))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="nafnet32_unc_blind_seed0")
    args = p.parse_args()
    res = {}
    val = load(args.run, "val")
    if val is not None:
        conds = [k.split("__")[0] for k in val]
        fit_pix = val["clean__pix"][val["clean__pix"][:, 4] < 0.5]
        res["val_halfB"] = report(
            "VAL: fit on clean, first half of subjects; evaluate second half",
            fit_pix, {c: val[f"{c}__pix"][val[f"{c}__pix"][:, 4] > 0.5]
                      for c in conds})
        test = load(args.run, "test")
        if test is not None:
            res["test"] = report(
                "TEST: fit on all val clean; evaluate all test subjects",
                val["clean__pix"],
                {k.split("__")[0]: v for k, v in test.items()})
    path = ROOT / "runs" / args.run / "calib_analysis.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
