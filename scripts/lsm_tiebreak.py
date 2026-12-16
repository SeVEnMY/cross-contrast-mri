"""Tie-break toward offset 0 for the learned slice matcher (LSM), from stored per-item results.

For each anchor, an LSM pick off != 0 is replaced by offset 0 when
    pmax - p(offset 0) <= eps.
With offset 0 the a25 input is the stored a25 input, so a replaced item's PSNR is taken
from the stored a25 result of that item and anchor (ctx_<split>_hyb.npz). Items the LSM
already sends to offset 0 match the stored a25 on average (EXPERIMENT_LOG 16, 16b), so no
GPU is needed. Policy as in eval_lsm.py: misalignment conditions use the good anchor, the
others the mean of both anchors' PSNR.

eps is chosen on val only: the grid value with the highest equal-weight mean over the 15
conditions (ties to the smaller eps). Test is then computed once, for the chosen eps and
for the tie-only rule (eps = 1e-6, no fitting).

Criteria fixed before the run (test, chosen eps):
  (1) mean(15) LSM+TB > mean(15) LSM;
  (2) worst condition LSM+TB - a25 > worst condition LSM - a25 (closer to 0);
  (3) every misalignment condition (misalign1-3, misalign_f05/f15/f25):
      LSM+TB - LSM >= -0.02 dB.

Inputs in --runs: lsm_<split>.npz/.json (eval_lsm.py) and ctx_<split>_hyb.npz (eval_ctx.py).
Usage: python lsm_tiebreak.py --runs runs --out runs/lsm_tb   (writes .json, prints the text)
"""
import argparse
import json
from pathlib import Path

import numpy as np

GRID = [1e-6, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
TIE = 1e-6
MIS_TOL = 0.02


def boot_ci(d, subj, n_boot=2000, seed=0):
    """Item-weighted mean of d with a subject-cluster bootstrap 95% CI
    (same as eval_anchor.boot_ci)."""
    us, inv = np.unique(subj, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv).astype(float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(us), size=(n_boot, len(us)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5))]


def load(split, runs):
    Z = np.load(runs / f"lsm_{split}.npz")
    H = np.load(runs / f"ctx_{split}_hyb.npz")
    J = json.loads((runs / f"lsm_{split}.json").read_text())
    C = {}
    for name, res in J["conditions"].items():
        key = name.replace("/", "_")
        pos = Z[key + "|pos"].astype(np.int64)
        for a in ("k", "shift", "target"):
            assert np.allclose(H[f"{key}|{a}"][pos].astype(float),
                               Z[f"{key}|{a}"].astype(float), atol=1e-4), \
                (name, a)
        c = {"mis": name.startswith("misalign"),
             "shift": Z[key + "|shift"].astype(float),
             "subj": H[key + "|subj"][pos]}
        for t in ("good", "bad"):
            c["L" + t] = Z[f"{key}|psnr_lsm_{t}"].astype(float)
            c["A" + t] = H[f"{key}|psnr_a25_{t}"][pos].astype(float)
            c["off" + t] = Z[f"{key}|off_{t}"].astype(float)
            c["m" + t] = (Z[f"{key}|pmax_{t}"].astype(float)
                          - Z[f"{key}|pcen_{t}"].astype(float))
        c["lsm"] = combine(c, c["Lgood"], c["Lbad"])
        c["a25"] = combine(c, c["Agood"], c["Abad"])
        for a in ("lsm", "a25"):
            assert abs(c[a].mean() - res[a]) < 1e-3, (name, a, c[a].mean(),
                                                      res[a])
        C[name] = c
    return C, J


def combine(c, g, b):
    return g if c["mis"] else 0.5 * (g + b)


def tiebreak(c, eps):
    out = {}
    for t in ("good", "bad"):
        sw = (c["off" + t] != 0) & (c["m" + t] <= eps)
        out[t] = np.where(sw, c["A" + t], c["L" + t])
        out["sw_" + t] = sw
    out["tb"] = combine(c, out["good"], out["bad"])
    off = np.where(out["sw_good"], 0.0, c["offgood"])
    out["acc"] = float((np.abs(off + c["shift"]) <= 0.5).mean())
    out["acc_lsm"] = float((np.abs(c["offgood"] + c["shift"]) <= 0.5).mean())
    return out


def report(C, eps, ci=True):
    R = {}
    for name, c in C.items():
        o = tiebreak(c, eps)
        r = {"n": int(len(o["tb"])), "lsm": float(c["lsm"].mean()),
             "tb": float(o["tb"].mean()), "a25": float(c["a25"].mean()),
             "acc_lsm": o["acc_lsm"], "acc_tb": o["acc"],
             "sw_good": float(o["sw_good"].mean()),
             "sw_bad": float(o["sw_bad"].mean())}
        if ci:
            r["tb-lsm"] = boot_ci(o["tb"] - c["lsm"], c["subj"])
            r["tb-a25"] = boot_ci(o["tb"] - c["a25"], c["subj"])
        R[name] = r
    mean = {a: float(np.mean([R[n][a] for n in R]))
            for a in ("lsm", "tb", "a25")}
    return {"eps": eps, "conditions": R, "mean": mean}


def fmt_split(L, title, rep, primary=None):
    L.append(f"## {title}: eps {rep['eps']:g}")
    L.append(f"{'cond':14s} {'n':>6s} {'acc_lsm':>7s} {'acc_tb':>7s} "
             f"{'sw_g':>6s} {'sw_b':>6s} {'a25':>7s} {'lsm':>7s} {'tb':>7s}  "
             f"{'tb-lsm [95% CI]':>22s}  {'tb-a25 [95% CI]':>22s}")
    for n, r in rep["conditions"].items():
        d1, d2 = r["tb-lsm"], r["tb-a25"]
        L.append(f"{n:14s} {r['n']:6d} {r['acc_lsm']:7.3f} {r['acc_tb']:7.3f} "
                 f"{r['sw_good']:6.3f} {r['sw_bad']:6.3f} {r['a25']:7.3f} "
                 f"{r['lsm']:7.3f} {r['tb']:7.3f}  "
                 f"{d1[0]:+.3f} [{d1[1]:+.3f},{d1[2]:+.3f}]  "
                 f"{d2[0]:+.3f} [{d2[1]:+.3f},{d2[2]:+.3f}]")
    m = rep["mean"]
    extra = f"  primary {primary:.3f}" if primary is not None else ""
    L.append(f"mean(15): a25 {m['a25']:.3f}  lsm {m['lsm']:.3f}  "
             f"tb {m['tb']:.3f}{extra}")


def criteria(rep):
    C = rep["conditions"]
    worst_lsm = min(r["lsm"] - r["a25"] for r in C.values())
    worst_tb = min(r["tb"] - r["a25"] for r in C.values())
    mis_worst = min(r["tb"] - r["lsm"] for n, r in C.items()
                    if n.startswith("misalign"))
    return {"c1_mean_tb_gt_lsm": rep["mean"]["tb"] > rep["mean"]["lsm"],
            "c2_worst_tb_vs_a25": worst_tb, "c2_worst_lsm_vs_a25": worst_lsm,
            "c2_ok": worst_tb > worst_lsm,
            "c3_worst_mis_tb_vs_lsm": mis_worst,
            "c3_ok": mis_worst >= -MIS_TOL}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/lsm_tb")
    args = p.parse_args()
    runs = Path(args.runs)

    V, JV = load("val", runs)
    grid = [report(V, e, ci=False) for e in GRID]
    best = max(range(len(GRID)),
               key=lambda i: (round(grid[i]["mean"]["tb"], 6), -i))
    eps = GRID[best]
    assert abs(grid[-1]["mean"]["tb"] - grid[-1]["mean"]["a25"]) < 1e-3
    val_sel = report(V, eps)
    val_tie = report(V, TIE)

    T, JT = load("test", runs)      # read once, after eps is fixed
    test_sel = report(T, eps)
    test_tie = report(T, TIE)
    out = {"grid": GRID, "chosen_eps": eps,
           "val_grid": [{"eps": g["eps"], "mean": g["mean"],
                         "per_cond_tb": {n: r["tb"] for n, r in
                                         g["conditions"].items()},
                         "sw_good": {n: r["sw_good"] for n, r in
                                     g["conditions"].items()}}
                        for g in grid],
           "val": {"chosen": val_sel, "tie": val_tie},
           "test": {"chosen": test_sel, "tie": test_tie},
           "criteria_test_chosen": criteria(test_sel),
           "criteria_test_tie": criteria(test_tie),
           "criteria_val_chosen": criteria(val_sel)}
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))

    L = ["# LSM + tie-break toward offset 0 (TB): replace an LSM pick != 0 by "
         "offset 0 when pmax - p(0) <= eps; replaced items take the stored "
         "a25 PSNR.",
         "# eps chosen on val (highest mean over 15 conditions); test computed "
         "once, for the chosen eps and for ties only (eps 1e-6).",
         "# sw_g / sw_b: share of items switched to 0 (good / bad anchor). "
         "acc: good-anchor pick right (|pick + shift| <= 0.5). Diffs: mean "
         "[95% subject-cluster bootstrap CI].",
         "## val grid (mean over 15 conditions; lsm "
         f"{grid[0]['mean']['lsm']:.3f}, a25 {grid[0]['mean']['a25']:.3f})"]
    for g in grid:
        sw = np.mean(list(g["conditions"][n]["sw_good"]
                          for n in g["conditions"]))
        L.append(f"  eps {g['eps']:<6g} tb {g['mean']['tb']:.4f}  "
                 f"(mean switched, good anchor {sw:.4f})")
    L.append(f"chosen eps: {eps:g}")
    pv = JV.get("mean", {}).get("primary")
    pt = JT.get("mean", {}).get("primary")
    fmt_split(L, "val, chosen", val_sel, pv)
    fmt_split(L, "val, ties only", val_tie, pv)
    fmt_split(L, "test, chosen", test_sel, pt)
    fmt_split(L, "test, ties only", test_tie, pt)
    for k in ("criteria_test_chosen", "criteria_test_tie"):
        L.append(f"## {k}: " + json.dumps(out[k]))
    print("\n".join(L))


if __name__ == "__main__":
    main()
