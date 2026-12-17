"""Summary of the end-to-end fine-tune (scripts/finetune_e2e.py) evaluated
with scripts/eval_lsm.py --tiebreak, against the stored per-item results.

Per condition and item: a25 (stored), LSM+TB (the stored LSM with ties sent
to offset 0, switched items taking the stored a25 PSNR; lsm_tiebreak.py) and
the arms (joint = A, frozen = B; policy as in eval_lsm: misalignment
conditions the good anchor, the others the mean of both anchors). Diffs:
mean [95% subject-cluster bootstrap CI]; for the equal-weight mean over the
15 conditions the bootstrap resamples subjects jointly across conditions.

Criteria for going to test, fixed before the run (val):
  (i)   mean(15) A > mean(15) LSM+TB;
  (ii)  no condition with A - LSM+TB < -0.05 dB;
  (iii) mean(15) A - B > 0 with the CI above 0.
Test A if (i) and (ii); test B as well if (iii) also holds.

Inputs in --runs: lsm_<split>.npz/.json, ctx_<split>_hyb.npz and, per arm,
<prefix>_<split>.npz/.json from eval_lsm.py.

    python scripts/e2e_summary.py --split val --runs runs \
        --arms joint:e2e_joint_seed0_val,frozen:e2e_frozen_seed0_val \
        --out runs/e2e_val
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lsm_tiebreak import TIE, boot_ci, combine, load, tiebreak  # noqa: E402

DROP_TOL = 0.05


def pooled(diffs, subjs, n_boot=2000, seed=0):
    """Equal-weight mean over conditions of item-weighted means, with a
    subject-cluster bootstrap resampling subjects jointly."""
    us = np.unique(np.concatenate(subjs))
    S, N = [], []
    for d, s in zip(diffs, subjs):
        inv = np.searchsorted(us, s)
        S.append(np.bincount(inv, weights=d, minlength=len(us)))
        N.append(np.bincount(inv, minlength=len(us)).astype(float))
    S, N = np.stack(S), np.stack(N)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(us), size=(n_boot, len(us)))
    bs = (S[:, idx].sum(2) / N[:, idx].sum(2)).mean(0)
    return [float(np.mean([d.mean() for d in diffs])),
            float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arms", required=True,
                    help="name:prefix,... (names joint and/or frozen)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = Path(args.runs)
    C, J = load(args.split, runs)
    arms = dict(a.split(":") for a in args.arms.split(","))
    assert set(arms) <= {"joint", "frozen"}, arms
    tag = {"joint": "A", "frozen": "B"}
    Z = {a: np.load(runs / f"{p}_{args.split}.npz") for a, p in arms.items()}
    AJ = {a: json.loads((runs / f"{p}_{args.split}.json").read_text())
          for a, p in arms.items()}
    for a in arms:
        assert AJ[a]["tiebreak"] and AJ[a]["stride"] == 1, (a, AJ[a]["stride"])

    names = list(C)
    per = {n: {} for n in names}
    items = {}
    for n in names:
        c, key = C[n], n.replace("/", "_")
        v = {"a25": c["a25"], "tb": tiebreak(c, TIE)["tb"]}
        for a in arms:
            z = Z[a]
            pos = z[key + "|pos"]
            assert len(pos) == len(c["a25"]) and np.array_equal(
                pos, np.arange(len(pos))), (a, n)
            assert np.allclose(z[key + "|shift"], c["shift"], atol=1e-4)
            g, b = (z[f"{key}|psnr_lsm_{t}"].astype(float)
                    for t in ("good", "bad"))
            v[tag[a]] = combine(c, g, b)
            per[n][f"acc_{tag[a]}"] = float(
                (np.abs(z[key + "|off_good"] + c["shift"]) <= 0.5).mean())
        items[n] = v
        r = per[n]
        r["n"] = int(len(c["a25"]))
        r["primary"] = J["conditions"][n]["primary"]
        for k_, x in v.items():
            r[k_] = float(x.mean())
        pairs = [("A", "a25"), ("A", "tb"), ("A", "B"), ("B", "tb"),
                 ("B", "a25")]
        for p_, q_ in pairs:
            if p_ in v and q_ in v:
                r[f"{p_}-{q_}"] = boot_ci(v[p_] - v[q_], c["subj"])
    have = [k_ for k_ in ("a25", "tb", "A", "B") if k_ in items[names[0]]]
    mean = {k_: float(np.mean([per[n][k_] for n in names])) for k_ in have}
    mean["primary"] = float(np.mean([per[n]["primary"] for n in names]))
    pool = {}
    for p_, q_ in (("A", "tb"), ("A", "B"), ("B", "tb"), ("A", "a25")):
        if p_ in have and q_ in have:
            pool[f"{p_}-{q_}"] = pooled(
                [items[n][p_] - items[n][q_] for n in names],
                [C[n]["subj"] for n in names])
    crit = {}
    if "A" in have:
        worst = min(per[n]["A"] - per[n]["tb"] for n in names)
        crit["i_mean_A_gt_tb"] = mean["A"] > mean["tb"]
        crit["ii_worst_A_minus_tb"] = worst
        crit["ii_ok"] = worst >= -DROP_TOL
        if "B" in have:
            ab = pool["A-B"]
            crit["iii_A_minus_B"] = ab
            crit["iii_ok"] = ab[0] > 0 and ab[1] > 0
        crit["test_A"] = bool(crit["i_mean_A_gt_tb"] and crit["ii_ok"])
        crit["test_B"] = bool(crit["test_A"] and crit.get("iii_ok", False))
    out = {"split": args.split, "arms": arms, "conditions": per,
           "mean": mean, "pooled": pool, "criteria": crit}
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))

    L = [f"# End-to-end fine-tune, {args.split} split: A = joint (LSM + a25, "
         "straight-through), B = frozen LSM (control); both evaluated with "
         "ties to offset 0.",
         "# a25 and primary: stored results; tb: stored LSM with ties to "
         "offset 0 (lsm_tiebreak.py). acc: good-anchor pick right. Diffs: "
         "mean [95% subject-cluster bootstrap CI].",
         f"{'cond':14s} {'n':>6s} " + " ".join(
             f"{'acc_' + k_:>6s}" for k_ in ("A", "B") if k_ in have) + " "
         + " ".join(f"{k_:>7s}" for k_ in ("a25", "primary", "tb", "A", "B")
                    if k_ in have or k_ == "primary")]
    for n in names:
        r = per[n]
        L.append(f"{n:14s} {r['n']:6d} " + " ".join(
            f"{r['acc_' + k_]:6.3f}" for k_ in ("A", "B") if k_ in have)
            + " " + " ".join(f"{r[k_]:7.3f}" for k_ in
                             ("a25", "primary", "tb", "A", "B")
                             if k_ in have or k_ == "primary"))
    L.append("mean(15)       " + " ".join(
        f"{k_} {mean[k_]:.3f}" for k_ in ("a25", "primary", "tb", "A", "B")
        if k_ in mean))
    for d in ("A-tb", "A-B", "B-tb", "A-a25"):
        if d in per[names[0]]:
            L.append(f"## {d}")
            for n in names:
                m, lo, hi = per[n][d]
                L.append(f"  {n:13s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
            if d in pool:
                m, lo, hi = pool[d]
                L.append(f"  {'mean(15)':13s} {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
    L.append("## criteria: " + json.dumps(crit))
    if "test_A" in crit:
        L.append(f"DECISION test_A={int(crit['test_A'])} "
                 f"test_B={int(crit['test_B'])}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
