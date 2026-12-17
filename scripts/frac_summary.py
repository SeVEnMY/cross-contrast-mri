"""Summary of arm C (scripts/finetune_e2e.py --arm frozen --frac-prob 0.5:
a25 fine-tuned with non-integer misalignment offsets as well) against an
integer-only reference arm, LSM+TB and a25, per item (EXPERIMENT_LOG 16e).

Reference: B (frozen LSM, integer offsets only) on val; A (joint, integer
offsets only) on test, since B was not run on test and A - B on val is
+0.0001 [-0.0016, +0.0018] (16d). Diffs: mean [95% subject-cluster bootstrap
CI]; group means (fractional = misalign_f05/f15/f25, integer = the other 12,
all 15) weight conditions equally and resample subjects jointly.

Criteria for going to test, fixed before the run (val, C - B):
  (a) fractional mean >= +0.10 dB with the CI above 0;
  (b) integer mean >= -0.02 dB and no integer condition below -0.05 dB.
Test C if both hold.

    python scripts/frac_summary.py --split val --runs runs \
        --c e2e_frac_seed0 --ref B:e2e_frozen_seed0 --out runs/frac_val
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_summary import pooled                                   # noqa: E402
from lsm_tiebreak import TIE, boot_ci, combine, load, tiebreak   # noqa: E402

FRAC_GAIN = 0.10
INT_MEAN_TOL = 0.02
INT_DROP_TOL = 0.05


def arm(runs, prefix, split, C):
    z = np.load(runs / f"{prefix}_{split}.npz")
    j = json.loads((runs / f"{prefix}_{split}.json").read_text())
    assert j["tiebreak"] and j["stride"] == 1, (prefix, j["stride"])
    out, acc = {}, {}
    for n, c in C.items():
        key = n.replace("/", "_")
        pos = z[key + "|pos"]
        assert len(pos) == len(c["a25"]) and np.array_equal(
            pos, np.arange(len(pos))), (prefix, n)
        assert np.allclose(z[key + "|shift"], c["shift"], atol=1e-4)
        g, b = (z[f"{key}|psnr_lsm_{t}"].astype(float)
                for t in ("good", "bad"))
        out[n] = combine(c, g, b)
        acc[n] = float((np.abs(z[key + "|off_good"] + c["shift"])
                        <= 0.5).mean())
    return out, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--c", required=True, help="prefix of arm C's eval")
    ap.add_argument("--ref", required=True, help="label:prefix, e.g. B:...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = Path(args.runs)
    C, J = load(args.split, runs)
    rl, rp = args.ref.split(":")
    vc, acc_c = arm(runs, args.c, args.split, C)
    vr, acc_r = arm(runs, rp, args.split, C)

    names = list(C)
    frac = [n for n in names if n.startswith("misalign_f")]
    intg = [n for n in names if n not in frac]
    assert len(frac) == 3 and len(intg) == 12, (frac, intg)
    per, items = {}, {}
    for n in names:
        c = C[n]
        v = {"a25": c["a25"], "tb": tiebreak(c, TIE)["tb"], "C": vc[n],
             rl: vr[n]}
        items[n] = v
        r = {"n": int(len(c["a25"])), "acc_C": acc_c[n],
             f"acc_{rl}": acc_r[n], "primary": J["conditions"][n]["primary"]}
        for k_, x in v.items():
            r[k_] = float(x.mean())
        for q_ in (rl, "tb", "a25"):
            r[f"C-{q_}"] = boot_ci(v["C"] - v[q_], c["subj"])
        per[n] = r
    groups = {"fractional": frac, "integer": intg, "all": names}
    pool = {}
    for gname, gn in groups.items():
        for q_ in (rl, "tb", "a25"):
            pool[f"{gname}|C-{q_}"] = pooled(
                [items[n]["C"] - items[n][q_] for n in gn],
                [C[n]["subj"] for n in gn])
    mean = {k_: float(np.mean([per[n][k_] for n in names]))
            for k_ in ("a25", "primary", "tb", rl, "C")}
    fr = pool[f"fractional|C-{rl}"]
    it = pool[f"integer|C-{rl}"]
    worst = min(per[n]["C"] - per[n][rl] for n in intg)
    crit = {"ref": rl,
            "a_fractional_C_minus_ref": fr,
            "a_ok": fr[0] >= FRAC_GAIN and fr[1] > 0,
            "b_integer_C_minus_ref": it,
            "b_worst_integer_condition": worst,
            "b_ok": it[0] >= -INT_MEAN_TOL and worst >= -INT_DROP_TOL}
    crit["test_C"] = bool(crit["a_ok"] and crit["b_ok"])
    out = {"split": args.split, "c": args.c, "ref": args.ref,
           "conditions": per, "mean": mean, "pooled": pool, "criteria": crit}
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))

    L = [f"# Arm C (a25 fine-tuned with integer and non-integer misalignment "
         f"offsets, LSM frozen), {args.split} split; reference {rl} = "
         f"{rp} (integer offsets only). Ties to offset 0 throughout.",
         "# a25 and primary: stored results; tb: stored LSM with ties to "
         "offset 0. acc: good-anchor pick right. Diffs: mean [95% "
         "subject-cluster bootstrap CI]; group means weight conditions "
         "equally.",
         f"{'cond':14s} {'n':>6s} {'acc_C':>6s} {'acc_' + rl:>6s} "
         f"{'a25':>7s} {'primary':>7s} {'tb':>7s} {rl:>7s} {'C':>7s}"]
    for n in names:
        r = per[n]
        L.append(f"{n:14s} {r['n']:6d} {r['acc_C']:6.3f} "
                 f"{r['acc_' + rl]:6.3f} {r['a25']:7.3f} {r['primary']:7.3f} "
                 f"{r['tb']:7.3f} {r[rl]:7.3f} {r['C']:7.3f}")
    L.append("mean(15)       " + " ".join(f"{k_} {mean[k_]:.3f}" for k_ in
                                          ("a25", "primary", "tb", rl, "C")))
    for q_ in (rl, "tb", "a25"):
        L.append(f"## C-{q_}")
        for n in names:
            m, lo, hi = per[n][f"C-{q_}"]
            L.append(f"  {n:13s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        for gname in groups:
            m, lo, hi = pool[f"{gname}|C-{q_}"]
            L.append(f"  {'mean ' + gname:13s} {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
    L.append("## criteria: " + json.dumps(crit))
    L.append(f"DECISION test_C={int(crit['test_C'])}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
