"""Tables for the 12-16 edge check (scripts/edge_check.py), validation only.

Check 1 is set beside the LOSO AUROC of the blind uncertainty network on the
same conditions (all 15597 items per condition there; 3000 evenly spaced
items per condition here).

    python scripts/edge_check_summary.py results/v2/edge_check/edge_check1_val.json \
        results/v2/edge_check/edge_check2_val.json > results/v2/edge_check_val.txt
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOSO = ROOT / ("results/v2/raw/pod2_v2/runs/nafnet32_unc_blind_seed0/"
               "eval_uncertainty_full_val.json")


def main(c1_path, c2_path):
    c1 = json.loads(Path(c1_path).read_text())
    c2 = json.loads(Path(c2_path).read_text())
    loso = json.loads(LOSO.read_text())
    lc, lp = loso["conditions"], loso["pooled"]
    ch1 = c1["check1"]
    scores = ("ngf_s0", "ngf_s1", "gmc_s0", "gmc_s1", "lap_max")
    print("EDGE CHECK, validation split (58 subjects), 2026-12-16")
    print(f"\nCHECK 1: AUROC clean vs condition (image score, source-derived "
          f"mask). Edge scores: {c1['n1']} evenly spaced items per "
          f"condition; LOSO: all items, from {LOSO.relative_to(ROOT)}.")
    print("  ngf = 1 - mean squared cosine of the two sources' gradient "
          "directions; gmc = 1 - corr of gradient magnitudes; s1 = Gaussian "
          "sigma 1 first; lap_max = single-source high-frequency baseline")
    print(f"  {'condition':13s} " + " ".join(f"{s:>7s}" for s in scores)
          + f" | {'LOSO':>6s} {'b':>6s} {'TTA':>6s}")
    for name, r in ch1.items():
        if name in ("clean", "pooled"):
            continue
        lr = lc[name]
        print(f"  {name:13s} " + " ".join(
            f"{r['auroc_' + s]:7.3f}" for s in scores)
            + f" | {lr['auroc_loso']:6.3f} {lr['auroc_b']:6.3f} "
            f"{lr['auroc_tta']:6.3f}")
    pr = ch1["pooled"]
    print(f"  {'pooled':13s} " + " ".join(f"{pr['auroc_' + s]:7.3f}"
                                         for s in scores)
          + f" | {lp['auroc_loso']:6.3f} {lp['auroc_b']:6.3f} "
          f"{lp['auroc_tta']:6.3f}   (clean vs all non-drop conditions)")

    print(f"\nCHECK 2: where the squared error sits. Edge band = top "
          f"{int(c2['band'] * 100)}% Sobel gradient magnitude of the clean "
          f"target inside head_fov; {c2['n2']} evenly spaced items per "
          f"condition, same items in every condition. share = error in band "
          f"/ all error (0.10 if uniform); excess = share of (condition - "
          f"clean) error that is in the band.")
    print(f"  {'condition':13s} {'model':6s} {'PSNR':>6s} {'band':>6s} "
          f"{'rest':>6s} {'share':>6s} {'excess':>7s}")
    for name, by in c2["check2"].items():
        for a in ("blind", "a25"):
            o = by[a]
            ex = o.get("excess_share")
            ex = "" if ex is None else f"{ex:7.3f}"
            print(f"  {name:13s} {a:6s} {o['psnr_all']:6.2f} "
                  f"{o['psnr_band']:6.2f} {o['psnr_rest']:6.2f} "
                  f"{o['share']:6.3f} {ex}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
