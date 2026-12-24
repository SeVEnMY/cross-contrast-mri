"""Volume-level MI slice re-selection as a baseline, from stored per-item results.

The hybrid re-selects the other source's slice per slice, from one pair of 2D slices.
If a whole series is displaced by the same number of slices, the scores of all its slices
can be pooled first, as any 3D registration does. This script asks how much of the
problem is left then. No network is run and nothing is fitted.

Virtual volumes. In the benchmark the offset sign is drawn per item, so one subject's
slices do not share an offset. The items of one condition are therefore grouped by
(subject, anchor contrast, other contrast, signed shift): inside a group every slice of the
other source is displaced by the same amount, as in a series moved as a whole. The
volume-level score of a candidate offset is the mean over the group of the stored per-slice
NMI; its argmax (ties to 0) is the pick of every item of the group. The groups hold only a
quarter (shifted) or half (unshifted) of a subject's slices, so this is conservative.

PSNR of an item for a pick o (network a25, anchor code given, no gate):
  o = -shift (whole shifts)  the input is the item's clean a25 input: stored clean PSNR;
  o = 0                      stored a25 PSNR of the condition;
  o = stored per-slice pick  stored hybrid PSNR;
  other                      the stored hybrid PSNR as a stand-in; the share is reported
                             (col. 'approx').
Policy as in eval_ctx.py: misalignment conditions use the right anchor, the others the mean
of both anchors.

Also from the same files:
  - pick accuracy against the number of slices pooled;
  - results on the items whose displaced source is T1. PD and T2 of IXI share their
    geometry, so only a displaced T1 can occur there;
  - the hybrid with the wrong anchor under misalignment;
  - detection of misalignment by the MI margin and by LOSO (AUROC against clean; true
    positive rate at the threshold with 5% false positives on clean validation items).

Reading fixed before the run: if the volume-level pick is right for >= 98% of the items in
clean and in misalign1-3 (test), a displacement shared by a whole series is solved by
pooling, and the benchmark's difficulty comes from deciding per slice.

--qc FILE (splits/qc_v2.json) also summarises the rigid PD->T1 parameters by site. Prediction
fixed before looking: if the header offset is a half-pixel convention of the Philips
exports, |tx| (left-right; in-plane for PD/T2, slice axis for T1) is about 0.47 mm at Guys
and HH and about 0 at IOP; ty (in-plane for both) is about 0; |tz| (in-plane for T1 only)
is about 0.47 mm.

    python volume_mi.py --runs runs --out runs/volume_mi --qc qc_v2.json > runs/volume_mi.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np

T, D = 0.22185763120651247, 0.0042504072189331055   # the paper's gate (seed 0)
NAMES = ("T1", "T2", "PD")
TIE = 1e-6


def boot_ci(d, subj, n_boot=2000, seed=0):
    us, inv = np.unique(subj, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv).astype(float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(us), size=(n_boot, len(us)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5))]


def auroc(neg, pos):
    x = np.concatenate([neg, pos])
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(cnt)
    r = (last - (cnt - 1) / 2.0)[inv]
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2.0) / (n0 * float(n1)))


def contrasts(target, k):
    """Contrast index of source k (0 / 1) of an item with this target."""
    first = np.where(target == 0, 1, 0)
    second = np.where(target == 2, 1, 2)
    return np.where(k == 0, first, second)


def load(split, runs):
    H = np.load(runs / ("ctx_%s_hyb.npz" % split))
    M = np.load(runs / ("mi_margin_%s.npz" % split))
    L = np.load(runs / ("lsm_%s.npz" % split))
    J = json.loads((runs / ("ctx_%s_hyb.json" % split)).read_text())
    W = int(M["Wmi"])
    C = {}
    for name in J["conditions"]:
        key = name.replace("/", "_") + "|"
        h = {f.split("|", 1)[1]: H[f] for f in H.files if f.startswith(key)}
        m = {f.split("|", 1)[1]: M[f] for f in M.files if f.startswith(key)}
        for a in ("k", "shift", "target", "subj"):
            assert np.allclose(h[a].astype(float), m[a].astype(float), atol=1e-4), \
                (name, a)
        n = len(h["loso"])
        pos = L[key + "pos"].astype(np.int64)
        assert len(pos) == n and (pos == np.arange(n)).all(), name
        c = {"mis": name.startswith("misalign"), "n": n,
             "shift": h["shift"].astype(float), "subj": h["subj"].astype(np.int64),
             "loso": h["loso"].astype(float),
             "blind": h["psnr_blind"].astype(float),
             "oracle": h["psnr_or_true"].astype(float)}
        target, k = h["target"].astype(np.int64), h["k"].astype(np.int64)
        c["target"], c["k"] = target, k
        for t, kk in (("good", k), ("bad", 1 - k)):       # kk: the re-selected source
            c["oth_" + t] = contrasts(target, kk)
            c["anc_" + t] = contrasts(target, 1 - kk)
            s = m["nmi_" + t].astype(float)
            c["nmi_" + t] = s
            c["pick_" + t] = s.argmax(1) - W
            c["d_" + t] = s.max(1) - s[:, W]
            c["A_" + t] = h["psnr_a25_" + t].astype(float)
            c["H_" + t] = h["psnr_a25h_" + t].astype(float)
            sw = (L[key + "off_" + t] != 0) & \
                (L[key + "pmax_" + t].astype(float)
                 - L[key + "pcen_" + t].astype(float) <= TIE)
            c["L_" + t] = np.where(sw, c["A_" + t],
                                   L[key + "psnr_lsm_" + t].astype(float))
        assert (c["pick_good"] == h["mi_pick"]).mean() > 0.999, name
        C[name] = c
    base = C["clean"]
    for name, c in C.items():
        for a in ("k", "target", "subj"):
            assert (c[a] == base[a]).all(), (name, a)
        rel = {"a25": combine(c, c["A_good"], c["A_bad"]).mean(),
               "hyb": combine(c, c["H_good"], c["H_bad"]).mean()}
        for a, v in rel.items():
            assert abs(v - J["conditions"][name][a]) < 1e-3, (name, a, v)
    return C, W


def combine(c, g, b):
    return g if c["mis"] else 0.5 * (g + b)


def groups(c, t):
    """Group index (n,) of each item: subject, anchor, other contrast, signed shift. In
    the bad-anchor pass the displaced source is the anchor, so the relative shift flips;
    it is the same for the whole group either way."""
    sh = np.round(c["shift"] * 2).astype(np.int64) + 20
    key = ((c["subj"] * 3 + c["anc_" + t]) * 3 + c["oth_" + t]) * 100 + sh
    _, inv = np.unique(key, return_inverse=True)
    return inv


def pooled_pick(s, inv, W):
    G = inv.max() + 1
    cnt = np.bincount(inv, minlength=G).astype(float)
    S = np.stack([np.bincount(inv, weights=s[:, j], minlength=G)
                  for j in range(s.shape[1])], 1) / cnt[:, None]
    p = S.argmax(1)
    p = np.where(S.max(1) - S[:, W] <= 1e-9, W, p) - W
    return p[inv], cnt


def windowed_pick(s, inv, W, N):
    """Pick from the N slices of the group nearest in order (the item included)."""
    out = np.zeros(len(s), dtype=np.int64)
    order = np.argsort(inv, kind="stable")
    b = np.flatnonzero(np.diff(inv[order])) + 1
    for idx in np.split(order, b):
        m = len(idx)
        w = min(N, m)
        cs = np.concatenate([np.zeros((1, s.shape[1])), np.cumsum(s[idx], 0)])
        lo = np.clip(np.arange(m) - w // 2, 0, m - w)
        S = cs[lo + w] - cs[lo]
        p = S.argmax(1)
        out[idx] = np.where(S.max(1) - S[:, W] <= 1e-9, W, p) - W
    return out


def psnr_for_pick(c, clean, t, pick):
    """Per-item PSNR for the pick, and the share that uses a stand-in."""
    v = c["H_" + t].copy()
    known = pick == c["pick_" + t]
    z = pick == 0
    v[z], known = c["A_" + t][z], known | z
    if c["mis"] and t == "good":
        r = np.abs(pick + c["shift"]) < 1e-6
        v[r], known = clean["A_good"][r], known | r
    return v, float(1 - known.mean())


def gated(c, t):
    use = (c["loso"] > T) & (c["d_" + t] >= D)
    return np.where(use, c["H_" + t], c["A_" + t])


def analyse(split, runs):
    C, W = load(split, runs)
    clean = C["clean"]
    R = {}
    for name, c in C.items():
        r = {"n": c["n"]}
        vol = {}
        for t in ("good", "bad"):
            inv = groups(c, t)
            pk, cnt = pooled_pick(c["nmi_" + t], inv, W)
            vol[t], ap = psnr_for_pick(c, clean, t, pk)
            if t == "good":
                ok = np.abs(pk + c["shift"]) <= 0.5
                ok1 = np.abs(c["pick_good"] + c["shift"]) <= 0.5
                r["groups"] = int(len(cnt))
                r["slices_per_group"] = float(np.median(cnt))
                r["acc_vol"], r["acc_slice"] = float(ok.mean()), float(ok1.mean())
                gi = np.unique(inv, return_index=True)[1]
                r["acc_vol_groups"] = float(ok[gi].mean())
                r["acc_by_N"] = {
                    str(N): float((np.abs(windowed_pick(c["nmi_good"], inv, W, N)
                                          + c["shift"]) <= 0.5).mean())
                    for N in (1, 2, 3, 5, 9, 15)}
                r["acc_by_pair"] = {}
                for a in range(3):
                    for o in range(3):
                        q = (c["anc_good"] == a) & (c["oth_good"] == o)
                        if q.any():
                            r["acc_by_pair"][NAMES[a] + "<-" + NAMES[o]] = [
                                float(ok1[q].mean()), float(ok[q].mean())]
                r["approx_good"] = ap
            else:
                r["approx_bad"] = ap
        pol = {"blind": c["blind"], "oracle": c["oracle"],
               "a25": combine(c, c["A_good"], c["A_bad"]),
               "hyb": combine(c, c["H_good"], c["H_bad"]),
               "primary": combine(c, gated(c, "good"), gated(c, "bad")),
               "lsm_tb": combine(c, c["L_good"], c["L_bad"]),
               "vol": combine(c, vol["good"], vol["bad"])}
        r["psnr"] = {a: float(v.mean()) for a, v in pol.items()}
        r["diff"] = {a: boot_ci(pol["vol"] - pol[a], c["subj"])
                     for a in ("a25", "primary", "lsm_tb")}
        if c["mis"]:
            q = c["oth_good"] == 0
            r["t1_displaced"] = {
                "n": int(q.sum()), "acc_slice": float(ok1[q].mean()),
                "acc_vol": float(ok[q].mean()),
                "psnr": {a: float(v[q].mean()) for a, v in pol.items()},
                "primary-a25": boot_ci((pol["primary"] - pol["a25"])[q], c["subj"][q]),
                "vol-primary": boot_ci((pol["vol"] - pol["primary"])[q], c["subj"][q])}
            wr = {"a25": c["A_bad"], "hyb": c["H_bad"], "primary": gated(c, "bad")}
            r["wrong_anchor"] = {a: float(v.mean()) for a, v in wr.items()}
            r["wrong_anchor"]["primary-blind"] = boot_ci(wr["primary"] - c["blind"],
                                                         c["subj"])
        R[name] = r
    mean = {a: float(np.mean([R[n]["psnr"][a] for n in R])) for a in R["clean"]["psnr"]}
    return C, {"conditions": R, "mean15": mean}


def detection(C, thr):
    out = {}
    cl = C["clean"]
    for name, c in C.items():
        if name == "clean":
            continue
        out[name] = {}
        for s, key in (("loso", "loso"), ("margin", "d_good")):
            out[name][s] = {"auroc": auroc(cl[key], c[key]),
                            "tpr": float((c[key] > thr[s]).mean())}
    out["clean_fpr"] = {"loso": float((cl["loso"] > thr["loso"]).mean()),
                        "margin": float((cl["d_good"] > thr["margin"]).mean())}
    return out


def qc_summary(path):
    q = json.loads(Path(path).read_text())
    out = {}
    for site in ("Guys", "HH", "IOP"):
        P = np.array([v["rigid"]["params_rad_mm"] for v in q.values()
                      if v["site"] == site and "params_rad_mm" in v.get("rigid", {})])
        dz = np.array([v["d_raw"]["identity"] for v in q.values()
                       if v["site"] == site and "identity" in v.get("d_raw", {})])
        out[site] = {"n": int(len(P)), "d_identity_slices": [
            float(x) for x in np.percentile(dz, [25, 50, 75])]}
        for j, a in enumerate(("rx", "ry", "rz", "tx", "ty", "tz")):
            v = np.degrees(P[:, j]) if j < 3 else P[:, j]
            out[site][a] = [float(x) for x in np.percentile(v, [25, 50, 75])]
    return out


def fmt3(d):
    return "%+.3f [%+.3f,%+.3f]" % tuple(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/volume_mi")
    p.add_argument("--qc", default=None)
    a = p.parse_args()
    runs = Path(a.runs)
    res = {"gate": [T, D]}
    print("# Volume-level MI re-selection from stored per-item results "
          "(scripts/volume_mi.py). Nothing fitted; seed 0.")
    print("# acc: share of items whose pick is the right slice (|pick + shift| <= 0.5). "
          "Diffs: mean [95% subject-cluster bootstrap CI].")
    thr = None
    for split in ("val", "test"):
        C, r = analyse(split, runs)
        if thr is None:
            thr = {"loso": float(np.percentile(C["clean"]["loso"], 95)),
                   "margin": float(np.percentile(C["clean"]["d_good"], 95))}
            res["thresholds_val_5pct"] = thr
        r["detection"] = detection(C, thr)
        res[split] = r
        cs = r["conditions"]
        print("\n## %s: pick accuracy and PSNR (a25 network; vol = volume-level MI, "
              "no gate)" % split)
        print("%-14s %6s %5s %4s %9s %8s | %7s %7s %7s %7s %7s | %6s %6s"
              % ("cond", "n", "grp", "sl", "acc_slice", "acc_vol", "a25", "hyb",
                 "primary", "lsm_tb", "vol", "appr_g", "appr_b"))
        for n, x in cs.items():
            q = x["psnr"]
            print("%-14s %6d %5d %4.0f %9.3f %8.3f | %7.3f %7.3f %7.3f %7.3f %7.3f | "
                  "%6.3f %6.3f"
                  % (n, x["n"], x["groups"], x["slices_per_group"], x["acc_slice"],
                     x["acc_vol"], q["a25"], q["hyb"], q["primary"], q["lsm_tb"],
                     q["vol"], x["approx_good"], x["approx_bad"]))
        m = r["mean15"]
        print("mean(15)  " + "  ".join("%s %.3f" % (k, v) for k, v in m.items()))
        print("## %s: vol minus" % split)
        for n, x in cs.items():
            print("  %-14s a25 %s   primary %s   lsm_tb %s"
                  % (n, fmt3(x["diff"]["a25"]), fmt3(x["diff"]["primary"]),
                     fmt3(x["diff"]["lsm_tb"])))
        print("## %s: pick accuracy against the number of slices pooled" % split)
        for n, x in cs.items():
            print("  %-14s " % n + "  ".join("N=%s %.3f" % (k, v)
                                             for k, v in x["acc_by_N"].items())
                  + "  all %.3f" % x["acc_vol"])
        print("## %s: accuracy by pair (anchor<-re-selected), per slice / volume" % split)
        for n in ("clean", "misalign1", "misalign3"):
            print("  %-10s " % n + "  ".join("%s %.3f/%.3f" % (k, v[0], v[1])
                  for k, v in cs[n]["acc_by_pair"].items()))
        print("## %s: only items with T1 displaced" % split)
        for n, x in cs.items():
            if "t1_displaced" in x:
                y = x["t1_displaced"]
                print("  %-13s n %5d acc %.3f/%.3f  " % (n, y["n"], y["acc_slice"],
                                                         y["acc_vol"])
                      + " ".join("%s %.2f" % (k, v) for k, v in y["psnr"].items())
                      + "  primary-a25 " + fmt3(y["primary-a25"])
                      + "  vol-primary " + fmt3(y["vol-primary"]))
        print("## %s: wrong anchor under misalignment" % split)
        for n, x in cs.items():
            if "wrong_anchor" in x:
                y = x["wrong_anchor"]
                print("  %-13s blind %.2f  a25 %.2f  hyb %.2f  primary %.2f  "
                      "primary-blind %s" % (n, x["psnr"]["blind"], y["a25"], y["hyb"],
                                            y["primary"], fmt3(y["primary-blind"])))
        de = r["detection"]
        print("## %s: detection against clean; thresholds at 5%% FPR on clean val "
              "(loso %.4f, margin %.5f); FPR here loso %.3f margin %.3f"
              % (split, thr["loso"], thr["margin"], de["clean_fpr"]["loso"],
                 de["clean_fpr"]["margin"]))
        for n, y in de.items():
            if n != "clean_fpr":
                print("  %-14s AUROC loso %.3f margin %.3f   TPR loso %.3f margin %.3f"
                      % (n, y["loso"]["auroc"], y["margin"]["auroc"], y["loso"]["tpr"],
                         y["margin"]["tpr"]))
    t = res["test"]["conditions"]
    acc = {n: t[n]["acc_vol"] for n in ("clean", "misalign1", "misalign2", "misalign3")}
    res["criterion_volume_acc_ge_098"] = bool(min(acc.values()) >= 0.98)
    print("\nCRITERION volume-level acc >= 0.98 in clean and misalign1-3 (test): %s  %s"
          % (res["criterion_volume_acc_ge_098"],
             "  ".join("%s %.4f" % kv for kv in acc.items())))
    if a.qc:
        res["qc"] = qc_summary(a.qc)
        print("\n## rigid PD->T1 parameters by site, quartiles 25/50/75 (deg, mm); "
              "d: header-aligned offset (slices)")
        for s, y in res["qc"].items():
            print("  %-4s n %d  d %s  " % (s, y["n"], "/".join(
                "%+.2f" % v for v in y["d_identity_slices"]))
                + "  ".join("%s %s" % (k, "/".join("%+.2f" % v for v in y[k]))
                            for k in ("tx", "ty", "tz", "rx", "ry", "rz")))
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    print("\nVOLUME_MI_OK")


if __name__ == "__main__":
    main()
