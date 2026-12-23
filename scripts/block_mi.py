"""When does pooling over slices stop being enough? Part of a series displaced.

volume_mi.py showed that a displacement shared by a whole series is found by pooling the
per-slice NMI over the series. Here only a contiguous block of the slices of a series is
displaced, as after a movement during a 2D multi-slice scan. No network is run: the block
takes the stored results of misalign{1,2,3}, the other slices of the same series take the
stored results of the clean condition.

Series. As in volume_mi.py: (subject, anchor contrast, other contrast, sign of the stored
shift), about 22 slices each, in slice order. A block is a contiguous run of
round(f * n) slices at a random start (seed 0), f in FRACS. Right anchor only.

Methods (network a25 in all but blind and lsm_tb):
  blind, a25, primary (the paper), lsm_tb (learned, per slice, tie to the centre slice);
  slice   per-slice NMI argmax;
  whole   one pick for the series: argmax of the mean NMI (ties to 0);
  potts   one pick per slice from the whole series: dynamic programming that maximises
          sum NMI - lam * (number of changes) - mu * (number of non-zero picks). lam and mu
          are chosen on val by the mean PSNR over all block conditions and clean.
PSNR of a pick o at a slice displaced by s: the stored a25 PSNR of the same item at a
displacement of |o + s| slices (0: clean; 1-3: misalign1-3, whose stored sign may be the
opposite one; > 3: misalign3). The share with > 3 is reported.

Reading fixed before the run: per-slice learned matching has a use that pooling does not
cover if, on test, lsm_tb - potts >= 0.1 dB with the 95% CI above 0 for at least one
displacement (1-3 slices) at a block of half the series or less. If not, simple pooling is
enough over this whole range.

    python block_mi.py --runs runs --out runs/block_mi > runs/block_mi.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import volume_mi as V  # noqa: E402

FRACS = (0.1, 0.25, 0.5, 0.75, 1.0)
LAMS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
MUS = (0.0, 0.0005, 0.001, 0.002, 0.004)
ORDER = ("blind", "a25", "slice", "primary", "whole", "potts", "lsm_tb")


def layout(inv):
    """Pad the groups to a (G, Lmax) table of item indices; -1 where empty."""
    order = np.argsort(inv, kind="stable")
    n = np.bincount(inv)
    tab = -np.ones((len(n), n.max()), dtype=np.int64)
    pos = np.arange(len(inv)) - np.repeat(np.cumsum(n) - n, n)
    tab[inv[order], pos] = order
    return tab, n


def potts(s, tab, lam, mu, W):
    """Best label path per group; s (n, 2W+1). Empty cells score 0 for every label."""
    G, Lm = tab.shape
    K = s.shape[1]
    u = np.where(np.arange(K) == W, 1e-9, -mu)[None, None]
    x = np.where(tab[..., None] >= 0, s[np.maximum(tab, 0)] + u, 0.0)
    f = x[:, 0]
    back = np.zeros((G, Lm, K), dtype=np.int64)
    g = np.arange(G)
    for i in range(1, Lm):
        b = f.argmax(1)
        jump = f[g, b][:, None] - lam
        stay = f >= jump
        back[:, i] = np.where(stay, np.arange(K)[None], b[:, None])
        f = np.where(stay, f, jump) + x[:, i]
    p = f.argmax(1)
    out = np.zeros(len(s), dtype=np.int64)
    for i in range(Lm - 1, -1, -1):
        q = tab[:, i] >= 0
        out[tab[q, i]] = p[q] - W
        p = back[g, i, p]
    return out


def scene(C, m, f, tab, n, rng):
    """Clean everywhere, misalign<m> inside one block per group."""
    c, cl = C["misalign%d" % m], C["clean"]
    b = np.maximum(1, np.round(f * n)).astype(np.int64)
    st = np.floor(rng.random(len(n)) * (n - b + 1)).astype(np.int64)
    col = np.arange(tab.shape[1])[None]
    q = (col >= st[:, None]) & (col < (st + b)[:, None]) & (tab >= 0)
    ins = np.zeros(c["n"], dtype=bool)
    ins[tab[q]] = True
    z = {"in": ins, "shift": np.where(ins, c["shift"], 0.0), "subj": c["subj"]}
    for a in ("A_good", "H_good", "L_good", "pick_good", "d_good", "loso", "blind"):
        z[a] = np.where(ins, c[a], cl[a])
    z["nmi"] = np.where(ins[:, None], c["nmi_good"], cl["nmi_good"])
    return z


def lookup(C, z, pick):
    e = np.abs(np.round(pick + z["shift"])).astype(np.int64)
    T = np.stack([C["clean"]["A_good"]] + [C["misalign%d" % j]["A_good"]
                                           for j in (1, 2, 3)], 1)
    return T[np.arange(len(e)), np.minimum(e, 3)], float((e > 3).mean()), e == 0


def scenes(C):
    out = {}
    rng = np.random.default_rng(0)
    for m in (1, 2, 3):
        inv = V.groups(C["misalign%d" % m], "good")
        tab, n = layout(inv)
        for f in FRACS:
            z = scene(C, m, f, tab, n, rng)
            z["inv"], z["tab"], z["f"], z["m"] = inv, tab, f, m
            out["m%d_f%.2f" % (m, f)] = z
    m1 = out["m1_f1.00"]
    z = scene(C, 1, 0.1, m1["tab"], np.bincount(m1["inv"]), np.random.default_rng(1))
    cl = C["clean"]
    z.update({"in": np.zeros(cl["n"], dtype=bool), "shift": np.zeros(cl["n"]),
              "nmi": cl["nmi_good"], "inv": m1["inv"], "tab": m1["tab"], "f": 0.0,
              "m": 0})
    for a in ("A_good", "H_good", "L_good", "pick_good", "d_good", "loso", "blind"):
        z[a] = cl[a]
    out["clean"] = z
    return out


def fit(C, S, W):
    best = None
    tabl = {}
    for lam in LAMS:
        for mu in MUS:
            v = np.mean([lookup(C, z, potts(z["nmi"], z["tab"], lam, mu, W))[0].mean()
                         for z in S.values()])
            tabl["%g/%g" % (lam, mu)] = float(v)
            if best is None or v > best[0] + 1e-12:
                best = (v, lam, mu)
    return best[1], best[2], tabl


def evaluate(C, S, W, lam, mu):
    R = {}
    for name, z in S.items():
        pk = {"slice": z["pick_good"],
              "whole": V.pooled_pick(z["nmi"], z["inv"], W)[0],
              "potts": potts(z["nmi"], z["tab"], lam, mu, W)}
        use = (z["loso"] > V.T) & (z["d_good"] >= V.D)
        pol = {"blind": z["blind"], "a25": z["A_good"],
               "primary": np.where(use, z["H_good"], z["A_good"]),
               "lsm_tb": z["L_good"]}
        r = {"m": z["m"], "f": z["f"], "share_in": float(z["in"].mean()), "acc": {},
             "over3": {}}
        for a, p in pk.items():
            pol[a], r["over3"][a], ok = lookup(C, z, p)
            r["acc"][a] = [float(ok.mean()),
                           float(ok[z["in"]].mean()) if z["in"].any() else None,
                           float(ok[~z["in"]].mean()) if (~z["in"]).any() else None]
        r["slice_check"] = [float(pol["slice"].mean()), float(z["H_good"].mean())]
        t1 = (C["clean"]["anc_good"] == 0) | (C["clean"]["oth_good"] == 0)
        for part, q in (("all", np.ones(len(t1), dtype=bool)), ("in", z["in"]),
                        ("out", ~z["in"]), ("t1_pairs", t1)):
            if q.any():
                r["psnr_" + part] = {a: float(pol[a][q].mean()) for a in ORDER}
        for ref in ("potts", "whole", "primary", "a25"):
            r["lsm_tb-" + ref] = V.boot_ci(pol["lsm_tb"] - pol[ref], z["subj"])
        r["lsm_tb-potts_t1"] = V.boot_ci((pol["lsm_tb"] - pol["potts"])[t1],
                                         z["subj"][t1])
        r["potts-a25"] = V.boot_ci(pol["potts"] - pol["a25"], z["subj"])
        R[name] = r
    return R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/block_mi")
    a = p.parse_args()
    runs = Path(a.runs)
    print("# Part of a series displaced (scripts/block_mi.py); stored results only. "
          "m: slices of displacement; f: displaced share of the series.")
    C, W = V.load("val", runs)
    S = scenes(C)
    lam, mu, tabl = fit(C, S, W)
    print("# potts fitted on val: lam %g mu %g" % (lam, mu))
    res = {"lam": lam, "mu": mu, "val_grid": tabl, "val": evaluate(C, S, W, lam, mu)}
    del C, S
    C, W = V.load("test", runs)
    res["test"] = evaluate(C, scenes(C), W, lam, mu)
    for split in ("val", "test"):
        R = res[split]
        for part, title in (("all", "all slices"), ("in", "displaced slices only"),
                            ("out", "the other slices"),
                            ("t1_pairs", "all slices, pairs with T1")):
            print("\n## %s: PSNR, %s" % (split, title))
            print("%-9s " % "scene" + " ".join("%7s" % x for x in ORDER))
            for n, r in R.items():
                if "psnr_" + part in r:
                    print("%-9s " % n + " ".join("%7.3f" % r["psnr_" + part][x]
                                                 for x in ORDER))
        print("\n## %s: right picks, displaced / other slices" % split)
        for n, r in R.items():
            print("%-9s " % n + "  ".join("%s %s/%s" % (x, *[
                "  -  " if v is None else "%.3f" % v for v in r["acc"][x][1:]])
                for x in ("slice", "whole", "potts"))
                + "   >3: %.3f %.3f %.3f" % tuple(r["over3"][x] for x in
                                                  ("slice", "whole", "potts"))
                + "   lookup vs stored hyb %.3f %.3f" % tuple(r["slice_check"]))
        print("\n## %s: differences [95%% CI]" % split)
        for n, r in R.items():
            print("%-9s " % n + "  ".join("%s %s" % (x, V.fmt3(r[x])) for x in
                  ("lsm_tb-potts", "lsm_tb-whole", "lsm_tb-primary", "potts-a25",
                   "lsm_tb-potts_t1")))
    hit = [n for n, r in res["test"].items() if 0 < r["f"] <= 0.5
           and r["lsm_tb-potts"][0] >= 0.1 and r["lsm_tb-potts"][1] > 0]
    res["criterion_scenes"] = hit
    print("\nCRITERION lsm_tb - potts >= 0.1 dB, CI above 0, block <= half (test): %s %s"
          % (bool(hit), " ".join(hit)))
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    print("\nBLOCK_MI_OK")


if __name__ == "__main__":
    main()
