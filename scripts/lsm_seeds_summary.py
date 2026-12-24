"""Seeds of the slice matcher (LSM) and of a25: the paper's correction numbers for every pair.

Reads the per-item files of eval_lsm_seeds.py (matcher i with a25 j) and the stored results
of each a25 (hybrid evaluation, MI scores, NMI tables of every slice from full_mi.py) and
computes, with the functions of full_mi.py, the numbers that the paper gives for seed 0:
PSNR and pick accuracy per condition, differences to a25, to MI per slice with the gate and
to MI per series, items with T1 displaced, detection, and the displaced blocks. Nothing is
fitted: the smoothing weights are those fitted on val (0.08, 0.002), and the gate of a25
seed 1 is the one refitted on val for that seed (results/v2/hybrid_gate2_seed1.txt).

Readings fixed before the run (12-23). The paper's statements hold across seeds if, for
matcher seeds 1 and 2 with a25 seed 0, and for matcher seed 1 with a25 seed 1 (test):
  (a) at 1, 2 and 3 slices the matcher is within 0.05 dB of the same a25 on clean inputs;
  (b) on clean and artifact inputs it is at most 0.05 dB below a25;
  (c) it beats gated MI per slice in all 15 conditions (CI above 0);
  (d) in the nine scenes with a block of at most half the series it beats both the smoothed
      and the gated MI (CI above 0).
A statement that fails for any of these pairs is reported as such in the paper. The paper
gives mean and SD over the three matcher seeds whatever the outcome.

    python lsm_seeds_summary.py --runs runs --tables runs/full_tables_test.npz \\
        --full results/v2/full_mi.json --out runs/lsm_seeds
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_mi as F    # noqa: E402
import volume_mi as V  # noqa: E402

GATE = {0: (V.T, V.D), 1: (0.2265, 0.00425)}     # a25 seed 1: replaced by --gate1 json if given
LAM, MU = 0.08, 0.002
WHOLE = ("misalign1", "misalign2", "misalign3")
NINE = ["m%d_f%.2f" % (m, f) for m in (1, 2, 3) for f in (0.10, 0.25, 0.50)]


def pair(runs, i, j, tag, tabs):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for src, dst in (("ctx_test%s.npz" % tag, "ctx_test_hyb.npz"),
                         ("ctx_test%s.json" % tag, "ctx_test_hyb.json"),
                         ("mi_margin_test.npz", "mi_margin_test.npz"),
                         ("lsmseeds_test_l%d_a%d.npz" % (i, j), "lsm_test.npz")):
            os.symlink((runs / src).resolve(), d / dst)
        V.T, V.D = GATE[j]
        C, W = V.load("test", d)
        sl, _ = F.items(C, tabs)
        whole = {}
        F.whole(C, tabs, sl, W, whole)
        r = {"lsm": F.lsm_breakdown(C, d, "test")}
        r["block"] = F.blocks(C, F.full_scenes(C, tabs, sl, W), W, LAM, MU)
        return r


def readings(r):
    L, B = r["lsm"], r["block"]
    clean = L["clean"]["psnr"]["a25"]
    other = [n for n in L if n == "clean" or "/" in n]
    q = {"a_worst_vs_clean": min(L[n]["psnr"]["lsm_tb"] for n in WHOLE) - clean,
         "b_worst_vs_a25": min(L[n]["diff"]["lsm_tb-a25"][0] for n in other),
         "c_lowest_ci_vs_gated": min(L[n]["diff"]["lsm_tb-primary"][1] for n in L),
         "d_lowest_ci_vs_smoothed": min(B[n]["lsm_tb-potts"][1] for n in NINE),
         "d_lowest_ci_vs_gated": min(B[n]["lsm_tb-primary"][1] for n in NINE)}
    q["ok"] = {"a": q["a_worst_vs_clean"] >= -0.05, "b": q["b_worst_vs_a25"] >= -0.05,
               "c": q["c_lowest_ci_vs_gated"] > 0,
               "d": min(q["d_lowest_ci_vs_smoothed"], q["d_lowest_ci_vs_gated"]) > 0}
    best = [min(B[n]["lsm_tb-potts"][0], B[n]["lsm_tb-primary"][0]) for n in NINE]
    q["best_mi_margin"] = [min(best), max(best)]
    best1 = [min(B[n]["lsm_tb-potts_t1"][0], B[n]["lsm_tb-primary_t1"][0]) for n in NINE]
    q["best_mi_margin_t1"] = [min(best1), max(best1)]
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--tables", required=True)
    p.add_argument("--full", required=True, help="results/v2/full_mi.json (seed 0, to check)")
    p.add_argument("--gate1", default=None, help="hybrid_gate2_seed1.json (exact thresholds)")
    p.add_argument("--n-lsm", type=int, default=3)
    p.add_argument("--n-a25", type=int, default=2)
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--out", default="runs/lsm_seeds")
    a = p.parse_args()
    runs = Path(a.runs)
    if a.gate1:
        g = json.loads(Path(a.gate1).read_text())["selected"]["primary"]
        assert abs(g["t"] - GATE[1][0]) < 1e-3 and abs(g["delta"] - GATE[1][1]) < 1e-4, g
        GATE[1] = (g["t"], g["delta"])
    z = np.load(a.tables)
    tabs = np.split(z["T"], np.cumsum(z["n"])[:-1])
    ij = [(i, j) for j in range(a.n_a25) for i in range(a.n_lsm)]
    with mp.get_context("fork").Pool(min(a.procs, len(ij))) as pool:
        got = pool.starmap(pair, [(runs, i, j, "_hyb" if j == 0 else "_hyb_s1", tabs)
                                  for i, j in ij], chunksize=1)
    R = {"l%d_a%d" % k: v for k, v in zip(ij, got)}
    out = {"lam": LAM, "mu": MU, "gate": {str(k): v for k, v in GATE.items()}, "pairs": R}

    print("# Seeds of the slice matcher (l0-l2) and of a25 (a0, a1), test split "
          "(scripts/lsm_seeds_summary.py). Matcher with ties to offset 0.")
    ref = json.loads(Path(a.full).read_text())["test"]
    d1 = max(abs(R["l0_a0"]["lsm"][n]["psnr"]["lsm_tb"] - ref["lsm"][n]["psnr"]["lsm_tb"])
             for n in ref["lsm"])
    d2 = max(abs(R["l0_a0"]["block"][n]["psnr_all"][c] - ref["block"][n]["psnr_all"][c])
             for n in ref["block"] for c in ref["block"][n]["psnr_all"])
    out["check_seed0"] = {"lsm": d1, "block": d2}
    print("# check, l0_a0 against full_mi.json: largest |difference| of the PSNR means: "
          "conditions %.4f, blocks %.4f dB" % (d1, d2))
    conds = list(R["l0_a0"]["lsm"])
    names = list(R)
    print("\n## PSNR of matcher + a25 (dB) / pick accuracy")
    print("  %-13s " % "cond" + " ".join("%14s" % n for n in names))
    for c in conds:
        print("  %-13s " % c + " ".join("%7.3f/%.4f" % (R[n]["lsm"][c]["psnr"]["lsm_tb"],
                                                       R[n]["lsm"][c]["acc"]) for n in names))
    m15 = {n: {k: float(np.mean([R[n]["lsm"][c]["psnr"][k] for c in conds]))
               for k in ("a25", "primary", "lsm_tb")} for n in names}
    out["mean15"] = m15
    for k in ("lsm_tb", "a25", "primary"):
        print("  mean15 %-6s " % k + " ".join("%14.3f" % m15[n][k] for n in names))
    print("\n## matcher seeds 0-2 with a25 seed 0: mean (SD) of PSNR and of the gain over a25")
    out["over_lsm_seeds"] = {}
    for c in conds:
        v = np.array([R["l%d_a0" % i]["lsm"][c]["psnr"]["lsm_tb"] for i in range(a.n_lsm)])
        g = v - R["l0_a0"]["lsm"][c]["psnr"]["a25"]
        s = v.std(ddof=1) if len(v) > 1 else 0.0
        out["over_lsm_seeds"][c] = {"psnr": v.tolist(), "mean": float(v.mean()), "sd": float(s),
                                    "gain_mean": float(g.mean())}
        print("  %-13s %7.3f (%.4f)  %+.3f" % (c, v.mean(), s, g.mean()))
    out["readings"] = {}
    print("\n## readings per pair")
    for n in names:
        q = out["readings"][n] = readings(R[n])
        print("  %s  (a) %+.3f %s  (b) %+.3f %s  (c) %+.3f %s  (d) %+.3f / %+.3f %s  best-MI margin "
              "%.3f to %.3f, T1 displaced %.3f to %.3f" % (
                  n, q["a_worst_vs_clean"], q["ok"]["a"], q["b_worst_vs_a25"], q["ok"]["b"],
                  q["c_lowest_ci_vs_gated"], q["ok"]["c"], q["d_lowest_ci_vs_smoothed"],
                  q["d_lowest_ci_vs_gated"], q["ok"]["d"], *q["best_mi_margin"],
                  *q["best_mi_margin_t1"]))
    print("\n## matcher minus a25 / gated MI at 1, 2, 3 slices; T1 displaced: minus a25; AUROC")
    for n in names:
        L = R[n]["lsm"]
        print("  %s  " % n + "  ".join(" ".join("%+.3f" % L[c]["diff"][k][0] for c in WHOLE)
                                       for k in ("lsm_tb-a25", "lsm_tb-primary"))
              + "  T1 " + " ".join("%+.3f" % L[c]["t1"]["diff"]["lsm_tb-a25"][0] for c in WHOLE)
              + "  AUROC " + " ".join("%.4f" % L[c]["auroc_1-p0"] for c in WHOLE))
    print("\n## displaced blocks: matcher minus smoothed MI / gated MI")
    print("  %-9s " % "scene" + " ".join("%14s" % n for n in names))
    for s in NINE:
        print("  %-9s " % s + " ".join("%+.3f/%+.3f " % (R[n]["block"][s]["lsm_tb-potts"][0],
                                                        R[n]["block"][s]["lsm_tb-primary"][0])
                                       for n in names))
    need = [n for n in ("l1_a0", "l2_a0", "l1_a1") if n in R]
    out["all_ok"] = {k: all(out["readings"][n]["ok"][k] for n in need) for k in "abcd"}
    print("\nREADINGS over %s: %s" % (" ".join(need), json.dumps(out["all_ok"])))
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))
    print("LSM_SEEDS_OK")


if __name__ == "__main__":
    main()
