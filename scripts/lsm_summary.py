"""Text summary of scripts/eval_lsm.py's JSON (learned slice matcher vs MI
re-selection and the stricter gate). Standard library only.

    python scripts/lsm_summary.py results/v2/lsm_val.json > results/v2/lsm_val.txt
"""
import json
import sys


def main():
    d = json.load(open(sys.argv[1]))
    C = d["conditions"]
    names = list(C)
    g = d.get("gate_primary") or {}
    L = []
    L.append("# Learned slice matcher (LSM) as the hybrid's re-selection step, "
             f"{d['split']} split ({d['n_subjects']} subjects, stride "
             f"{d['stride']}), no gate.")
    L.append("# LSM picks the other source's slice (offsets -3..3) against the "
             "anchor's centre slice; the frozen a25 reads the re-centred window.")
    L.append("# a25, hyb (MI re-selection, ungated) and primary (stricter gate "
             f"t {g.get('t', float('nan')):.4f}, delta "
             f"{g.get('delta', float('nan')):.5f}) are the stored per-item "
             "results of the same items (an earlier run).")
    L.append("# acc: share of items whose good-anchor pick is the right slice "
             "(|pick + shift| <= 0.5). Diffs: mean [95% subject-cluster "
             "bootstrap CI].")
    L.append("## PSNR (dB) and pick accuracy")
    L.append(f"{'cond':14s}{'n':>7s}{'lsm_acc':>9s}{'mi_acc':>8s}"
             f"{'a25':>9s}{'hyb':>9s}{'primary':>9s}{'lsm':>9s}")
    for n in names:
        c = C[n]
        L.append(f"{n:14s}{c['n']:7d}{c['lsm_acc']:9.3f}{c['mi_acc']:8.3f}"
                 f"{c['a25']:9.3f}{c['hyb']:9.3f}{c['primary']:9.3f}"
                 f"{c['lsm']:9.3f}")
    m = d["mean"]
    L.append(f"{'mean(15)':14s}{'':7s}{'':9s}{'':8s}{m['a25']:9.3f}"
             f"{m['hyb']:9.3f}{m['primary']:9.3f}{m['lsm']:9.3f}")
    for b in ("a25", "primary", "hyb"):
        L.append(f"## lsm - {b}")
        for n in names:
            v, lo, hi = C[n]["diff"][f"lsm-{b}"]
            star = "*" if lo > 0 or hi < 0 else " "
            L.append(f"  {n:14s}{v:+.2f} [{lo:+.2f},{hi:+.2f}]{star}")
    L.append("## checks (|LSM - stored| where the input is the same; "
             "nonzero only from GPU / batch numerics)")
    mx = {k: max((C[n]["checks"][k] or 0.0) for n in names)
          for k in ("pick0_good_maxdiff", "pick0_bad_maxdiff",
                    "same_as_mi_good_maxdiff")}
    L.append("  " + "  ".join(f"{k} {v:.4f}" for k, v in mx.items()))
    if "criteria" in d:
        cr = d["criteria"]
        L.append("## criteria (fixed before the run)")
        L.append(f"  (a) LSM acc >= MI acc in every condition: "
                 f"{cr['a_hit_ge_mi']}")
        extra = (f"; > 31.582: {cr['b_mean_gt_31582']}"
                 if d["split"] == "val" else "")
        L.append(f"  (b) mean(15) LSM > primary on the same items: "
                 f"{cr['b_mean_gt_primary']} ({m['lsm']:.3f} vs "
                 f"{m['primary']:.3f}){extra}")
        L.append(f"  (c) worst condition LSM - a25 >= -0.10 dB: {cr['c_ok']} "
                 f"(worst {cr['c_worst_vs_a25']:+.3f})")
    print("\n".join(L))


if __name__ == "__main__":
    main()
