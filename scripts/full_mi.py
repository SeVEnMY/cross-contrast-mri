"""Pooled MI with every slice of the series, and breakdowns of the stored LSM results.

volume_mi.py and block_mi.py pool the NMI scores stored per evaluation item, and the items
hold only a quarter to a half of a subject's slices for a given contrast pair. Here the NMI
of eval_ctx.nmi_pick is computed for every slice of every val and test subject, all six
ordered contrast pairs and offsets of -6..6 slices in half-slice steps, from the clean
stacks (slices_v2.tar), so that pooled methods see the whole series. Numpy only.

Checks: the tables must reproduce the stored per-item scores (mi_margin_<split>.npz) of
clean, misalign1-3 and the fractional offsets.

1. Whole series displaced (clean, misalign1-3, f05, f15, f25): one offset per series, the
   argmax of the mean NMI over all its slices. PSNR lookup as in volume_mi.py. The artifact
   conditions keep the picks of volume_mi.py (stored items only).
2. A contiguous block displaced: as in block_mi.py, but the block and the pooling use all
   slices of the series; PSNR is evaluated on the stored items. The offset is relative to
   the anchor's slices, and the candidates come from an intact series of the other
   contrast: the situation of an anchor (and target) acquired slice by slice in this plane
   with a movement in between, and a 3D source. lam, mu refitted on val.
3. LSM + tie-break (stored picks and PSNRs): by contrast pair, on T1-displaced items, by
   target, with the wrong anchor, and as a detector (1 - p(offset 0)).

Reading fixed before the run: the conclusions of EXPERIMENT_LOG 17 stand if, on test, (a)
the whole-series pick is right for >= 98% of the items in clean and misalign1-3, and (b)
LSM + tie-break beats the Potts path by >= 0.1 dB with the CI above 0 for at least one
displacement at a block of half the series or less.

    python full_mi.py --runs runs --tar slices_v2.tar --splits splits --out runs/full_mi
"""
import argparse
import io
import json
import multiprocessing as mp
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_mi as B  # noqa: E402
import volume_mi as V  # noqa: E402

CON = ("t1", "t2", "pd")
PAIRS = [(a, o) for a in range(3) for o in range(3) if a != o]
NB, HALF = 32, 12                      # histogram bins; offsets -6..6 in half slices
FULL = ("clean", "misalign1", "misalign2", "misalign3", "misalign_f05", "misalign_f15",
        "misalign_f25")


def quant(x):
    lo, hi = x.min(), x.max()
    v = np.round((x - lo) / (hi - lo + np.float32(1e-6)) * np.float32(NB - 1))
    return np.clip(v, 0, NB - 1).astype(np.int16).ravel()


def foreground(x, margin=0.3):
    c = np.concatenate([x[:8, :8].ravel(), x[:8, -8:].ravel(), x[-8:, :8].ravel(),
                        x[-8:, -8:].ravel()])
    return np.flatnonzero((x > np.sort(c)[(len(c) - 1) // 2] + np.float32(margin)).ravel())


def nmi(joint):
    p = joint / max(joint.sum(), 1.0)

    def ent(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()
    return (ent(p.sum(1)) + ent(p.sum(0))) / max(ent(p.ravel()), 1e-6)


def subject_table(st):
    """st (3, n, H, W) -> (n, 6 pairs, 25 offsets) NMI; offset index h = 2 * d + HALF."""
    n = st.shape[1]
    q, ref, fgs = [], [], []
    for c in range(3):
        x = st[c].astype(np.float32)
        qs = []
        for h in range(2 * n - 1):
            lo = h // 2
            s = x[lo] if h % 2 == 0 else np.float32(0.5) * x[lo] + np.float32(0.5) * x[lo + 1]
            qs.append(quant(s))
        q.append(qs)
        fgs.append([foreground(x[i]) for i in range(n)])
    out = np.zeros((n, 6, 2 * HALF + 1), dtype=np.float32)
    for ip, (a, o) in enumerate(PAIRS):
        for i in range(n):
            fg = fgs[a][i]
            qa = q[a][2 * i][fg].astype(np.int64) * NB
            last = None
            for h in range(-HALF, HALF + 1):
                p = min(max(2 * i + h, 0), 2 * n - 2)
                if p != last:
                    j = np.bincount(qa + q[o][p][fg], minlength=NB * NB)
                    v = nmi(j.reshape(NB, NB).astype(float))
                    last = p
                out[i, ip, h + HALF] = v
    return out


def _work(args):
    tar, name = args
    with tarfile.open(tar) as t:
        m = _work.members.get(name) if hasattr(_work, "members") else None
        if m is None:
            _work.members = {x.name.split("/")[-1]: x for x in t.getmembers()}
            m = _work.members[name]
        d = np.load(io.BytesIO(t.extractfile(m).read()))
        st = np.stack([d[c] for c in CON], 0)
    return subject_table(st)


def tables(tar, subjects, procs):
    with mp.Pool(procs) as pool:
        return pool.map(_work, [(tar, s + ".npz") for s in subjects], chunksize=1)


def pair_index(a, o):
    return a * 2 + o - (o > a)


def items(C, tabs):
    """Slice index and subject of every stored item; all items must be valid."""
    n = np.array([len(t) for t in tabs])
    sub = np.repeat(np.arange(len(n)), n)
    sl = np.concatenate([np.arange(k) for k in n])
    c = C["clean"]
    assert c["n"] == 3 * len(sub), (c["n"], len(sub))
    assert (np.repeat(sub, 3) == c["subj"]).all()
    assert (np.tile(np.arange(3), len(sub)) == c["target"]).all()
    return np.repeat(sl, 3), n


def scores(tabs, sub, sl, pr, shift, W):
    """NMI of offsets -W..W around the displaced position, per row."""
    h0 = np.round(2 * shift).astype(np.int64) + HALF
    out = np.zeros((len(sub), 2 * W + 1))
    first = np.concatenate([[0], np.cumsum([len(t) for t in tabs])])
    T = np.concatenate(tabs, 0)
    for k, d in enumerate(range(-W, W + 1)):
        out[:, k] = T[first[sub] + sl, pr, h0 + 2 * d]
    return out


def argmax0(S, W):
    p = S.argmax(-1)
    return np.where(S.max(-1) - S[..., W] <= 1e-9, W, p) - W


def series_pick(tabs, W):
    """dict shift2 -> (n_subj, 6) pick of the mean score over all slices."""
    M = np.stack([t.mean(0) for t in tabs], 0).astype(float)        # (S, 6, 25)
    return {s2: argmax0(M[:, :, [s2 + HALF + 2 * d for d in range(-W, W + 1)]], W)
            for s2 in range(-6, 7)}


def whole(C, tabs, sl, W, res):
    picks = series_pick(tabs, W)
    clean = C["clean"]
    chk = {}
    for name in FULL:
        c = C[name]
        s2 = np.round(2 * c["shift"]).astype(np.int64)
        r, v = {}, {}
        for t in ("good", "bad"):
            pr = pair_index(c["anc_" + t], c["oth_" + t])
            if c["mis"] and t == "bad":
                break
            S = scores(tabs, c["subj"], sl, pr, c["shift"], W)
            chk[name + "_" + t] = float(np.abs(S - c["nmi_" + t]).max())
            pk = np.zeros(c["n"], dtype=np.int64)
            for u in np.unique(s2):
                q = s2 == u
                pk[q] = picks[int(u)][c["subj"][q], pr[q]]
            v[t], ap = V.psnr_for_pick(c, clean, t, pk)
            r["approx_" + t] = ap
            if t == "good":
                ok = np.abs(pk + c["shift"]) <= 0.5
                r["acc"] = float(ok.mean())
                r["acc_t1_displaced"] = float(ok[c["oth_good"] == 0].mean())
        if name.startswith("misalign") and "_f" not in name:
            m = int(name[-1])
            r["acc_series"] = float(np.mean([(picks[2 * s] == -s).mean() for s in (-m, m)]))
        elif name == "clean":
            r["acc_series"] = float((picks[0] == 0).mean())
        c["volf"] = v["good"] if c["mis"] else 0.5 * (v["good"] + v["bad"])
        res[name] = r
    res["max_abs_diff_to_stored_scores"] = chk


def series_rows(C, m, tabs, sl):
    """Rows (series, slice) of all series; per item its row. Series: subject, pair, sign."""
    c = C["misalign%d" % m]
    n = np.array([len(t) for t in tabs])
    ns = len(n)
    sid = lambda s, p, g: (s * 6 + p) * 2 + g                         # noqa: E731
    lens = np.repeat(n, 12)
    first = np.concatenate([[0], np.cumsum(lens)])
    sub = np.repeat(np.repeat(np.arange(ns), 12), lens)
    pr = np.repeat(np.tile(np.repeat(np.arange(6), 2), ns), lens)
    sg = np.repeat(np.tile([-1, 1], 6 * ns), lens)
    pos = np.arange(first[-1]) - np.repeat(first[:-1], lens)
    tab = -np.ones((len(lens), n.max()), dtype=np.int64)
    ser = np.repeat(np.arange(len(lens)), lens)
    tab[ser, pos] = np.arange(first[-1])
    g = (c["shift"] > 0).astype(np.int64)
    row = first[sid(c["subj"], pair_index(c["anc_good"], c["oth_good"]), g)] + sl
    return {"sub": sub, "pr": pr, "sg": sg, "pos": pos, "ser": ser, "tab": tab,
            "lens": lens, "row": row}


def full_scenes(C, tabs, sl, W):
    out = {}
    rng = np.random.default_rng(0)
    for m in (0, 1, 2, 3):
        R = series_rows(C, max(m, 1), tabs, sl)
        c, cl = C["misalign%d" % max(m, 1)], C["clean"]
        s0 = scores(tabs, R["sub"], R["pos"], R["pr"], np.zeros(len(R["sub"])), W)
        s1 = scores(tabs, R["sub"], R["pos"], R["pr"], R["sg"] * float(m), W)
        for f in (B.FRACS if m else (0.0,)):
            n = R["lens"]
            b = np.round(f * n).astype(np.int64) if m else 0 * n
            st = np.floor(rng.random(len(n)) * (n - b + 1)).astype(np.int64)
            inr = (R["pos"] >= st[R["ser"]]) & (R["pos"] < (st + b)[R["ser"]])
            ins = inr[R["row"]]
            z = {"m": m, "f": f, "in": ins, "subj": c["subj"], "R": R,
                 "shift": np.where(ins, c["shift"], 0.0),
                 "S": np.where(inr[:, None], s1, s0)}
            for a in ("A_good", "H_good", "L_good", "pick_good", "d_good", "loso", "blind"):
                z[a] = np.where(ins, c[a], cl[a])
            out["m%d_f%.2f" % (m, f) if m else "clean"] = z
    return out


def path(z, lam, mu, W):
    return B.potts(z["S"], z["R"]["tab"], lam, mu, W)[z["R"]["row"]]


def whole_pick(z, W):
    G = len(z["R"]["lens"])
    S = np.stack([np.bincount(z["R"]["ser"], weights=z["S"][:, j], minlength=G)
                  for j in range(2 * W + 1)], 1) / z["R"]["lens"][:, None]
    return argmax0(S, W)[z["R"]["ser"]][z["R"]["row"]]


def fit(C, Z, W):
    best, tab = None, {}
    for lam in B.LAMS + (0.64, 1.28):
        for mu in B.MUS:
            v = float(np.mean([B.lookup(C, z, path(z, lam, mu, W))[0].mean()
                               for z in Z.values()]))
            tab["%g/%g" % (lam, mu)] = v
            if best is None or v > best[0] + 1e-12:
                best = (v, lam, mu)
    return best[1], best[2], tab


def blocks(C, Z, W, lam, mu):
    R = {}
    t1 = C["clean"]["oth_good"] == 0
    for name, z in Z.items():
        use = (z["loso"] > V.T) & (z["d_good"] >= V.D)
        pol = {"blind": z["blind"], "a25": z["A_good"],
               "primary": np.where(use, z["H_good"], z["A_good"]), "lsm_tb": z["L_good"]}
        r = {"m": z["m"], "f": z["f"], "share_in": float(z["in"].mean()), "acc": {}}
        for a, p in (("slice", z["pick_good"]), ("whole", whole_pick(z, W)),
                     ("potts", path(z, lam, mu, W))):
            pol[a], _, ok = B.lookup(C, z, p)
            r["acc"][a] = [float(ok[q].mean()) if q.any() else None
                           for q in (np.ones(len(ok), bool), z["in"], ~z["in"])]
        for part, q in (("all", np.ones(len(t1), bool)), ("in", z["in"]), ("out", ~z["in"]),
                        ("t1", t1)):
            if q.any():
                r["psnr_" + part] = {a: float(pol[a][q].mean()) for a in B.ORDER}
        for x, y in (("lsm_tb", "potts"), ("lsm_tb", "whole"), ("lsm_tb", "primary"),
                     ("potts", "a25"), ("lsm_tb", "a25")):
            d = pol[x] - pol[y]
            r[x + "-" + y] = V.boot_ci(d, z["subj"])
            r[x + "-" + y + "_t1"] = V.boot_ci(d[t1], z["subj"][t1])
        R[name] = r
    return R


def lsm_breakdown(C, runs, split):
    L = np.load(runs / ("lsm_%s.npz" % split))
    out = {}
    pc = {}
    for name, c in C.items():
        key = name.replace("/", "_") + "|"
        off = L[key + "off_good"].astype(np.int64)
        tie = (L[key + "pmax_good"].astype(float) - L[key + "pcen_good"]) <= V.TIE
        off = np.where((off != 0) & tie, 0, off)
        ok = np.abs(off + c["shift"]) <= 0.5
        pc[name] = 1 - L[key + "pcen_good"].astype(float)
        r = {"acc": float(ok.mean()), "nonzero": float((off != 0).mean()), "acc_by_pair": {}}
        for a, o in PAIRS:
            q = (c["anc_good"] == a) & (c["oth_good"] == o)
            r["acc_by_pair"][V.NAMES[a] + "<-" + V.NAMES[o]] = float(ok[q].mean())
        pol = {"blind": c["blind"], "oracle": c["oracle"],
               "a25": V.combine(c, c["A_good"], c["A_bad"]),
               "primary": V.combine(c, V.gated(c, "good"), V.gated(c, "bad")),
               "lsm_tb": V.combine(c, c["L_good"], c["L_bad"])}
        if "volf" in c:
            pol["volf"] = c["volf"]
        r["psnr"] = {a: float(v.mean()) for a, v in pol.items()}
        r["psnr_by_target"] = {V.NAMES[t]: {a: float(v[c["target"] == t].mean())
                                            for a, v in pol.items()} for t in range(3)}
        r["diff"] = {"lsm_tb-" + a: V.boot_ci(pol["lsm_tb"] - pol[a], c["subj"])
                     for a in pol if a != "lsm_tb"}
        if c["mis"]:
            q = c["oth_good"] == 0
            r["t1"] = {"acc": float(ok[q].mean()),
                       "psnr": {a: float(v[q].mean()) for a, v in pol.items()},
                       "diff": {"lsm_tb-" + a: V.boot_ci((pol["lsm_tb"] - pol[a])[q],
                                                         c["subj"][q])
                                for a in pol if a != "lsm_tb"}}
            r["wrong_anchor"] = {"blind": float(c["blind"].mean()),
                                 "a25": float(c["A_bad"].mean()),
                                 "lsm_tb": float(c["L_bad"].mean()),
                                 "lsm_tb-blind": V.boot_ci(c["L_bad"] - c["blind"],
                                                           c["subj"])}
        out[name] = r
    for name in C:
        if name != "clean":
            out[name]["auroc_1-p0"] = V.auroc(pc["clean"], pc[name])
    return out


def example(C, sl, subjects, M, runs):
    """Stored LSM pick of the item shown in the paper's figures."""
    L = np.load(runs / "lsm_test.npz")
    s, t = subjects.index(M["subject"]), CON.index(M["target"])
    c = C["clean"]
    j = np.flatnonzero((c["subj"] == s) & (sl == M["slice"]) & (c["target"] == t))
    assert len(j) == 1
    j = int(j[0])
    out = {"item": j, "k_is_affected": bool(CON[int(c["oth_good"][j])] == M["affected"])}
    for name in ("misalign2", "rician/sev", "motion/sev"):
        key = name.replace("/", "_") + "|"
        out[name] = {a: float(L[key + a][j]) for a in
                     ("off_good", "pmax_good", "pcen_good", "psnr_lsm_good", "shift")}
        out[name]["a25"] = float(C[name]["A_good"][j])
        out[name]["hyb"] = float(C[name]["H_good"][j])
        out[name]["blind"] = float(C[name]["blind"][j])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--tar", required=True)
    p.add_argument("--splits", default="splits")
    p.add_argument("--example", default=None, help="results/v2/examples/examples.json")
    p.add_argument("--procs", type=int, default=2)
    p.add_argument("--out", default="runs/full_mi")
    a = p.parse_args()
    runs, t0 = Path(a.runs), time.time()
    res = {}
    lam = mu = None
    print("# Pooled MI with every slice (scripts/full_mi.py). acc: share of items with the "
          "right slice; diffs: mean [95% subject-cluster bootstrap CI].")
    for split in ("val", "test"):
        cache = runs / ("full_tables_%s.npz" % split)
        subjects = [x.strip() for x in open(Path(a.splits) / (split + ".txt")) if x.strip()]
        if cache.exists():
            z = np.load(cache)
            tabs = np.split(z["T"], np.cumsum(z["n"])[:-1])
        else:
            tabs = tables(a.tar, subjects, a.procs)
            np.savez_compressed(cache, T=np.concatenate(tabs, 0),
                                n=np.array([len(t) for t in tabs]))
        sys.stderr.write("%s tables %.0f s\n" % (split, time.time() - t0))
        C, W = V.load(split, runs)
        sl, n = items(C, tabs)
        r = {"n_slices_median": float(np.median(n)), "whole": {}}
        whole(C, tabs, sl, W, r["whole"])
        chk = r["whole"]["max_abs_diff_to_stored_scores"]
        print("\n## %s: %d subjects, %d slices each (median); largest difference to the "
              "stored scores %.2e" % (split, len(n), np.median(n), max(chk.values())))
        assert max(chk.values()) < 1e-3, chk
        r["lsm"] = lsm_breakdown(C, runs, split)
        print("## %s: whole series displaced, one offset from all slices (volf)" % split)
        for name in FULL:
            x, y = r["whole"][name], r["lsm"][name]
            print("  %-13s acc %.4f (series %s, T1 displaced %.4f)  "
                  % (name, x["acc"], "%.4f" % x["acc_series"] if "acc_series" in x else "-",
                     x["acc_t1_displaced"])
                  + " ".join("%s %.3f" % kv for kv in y["psnr"].items())
                  + "  lsm_tb-volf " + V.fmt3(y["diff"]["lsm_tb-volf"])
                  + "  approx %.3f" % x["approx_good"])
        print("## %s: LSM + tie-break" % split)
        for name, y in r["lsm"].items():
            print("  %-13s acc %.3f nonzero %.3f auroc %s  pairs %s"
                  % (name, y["acc"], y["nonzero"],
                     "%.3f" % y["auroc_1-p0"] if "auroc_1-p0" in y else "  -  ",
                     " ".join("%s %.3f" % kv for kv in y["acc_by_pair"].items())))
        print("## %s: T1 displaced" % split)
        for name, y in r["lsm"].items():
            if "t1" in y:
                print("  %-13s acc %.3f " % (name, y["t1"]["acc"])
                      + " ".join("%s %.2f" % kv for kv in y["t1"]["psnr"].items())
                      + "  " + "  ".join("%s %s" % (k, V.fmt3(v))
                                         for k, v in y["t1"]["diff"].items()))
        print("## %s: wrong anchor" % split)
        for name, y in r["lsm"].items():
            if "wrong_anchor" in y:
                w = y["wrong_anchor"]
                print("  %-13s blind %.2f a25 %.2f lsm_tb %.2f  lsm_tb-blind %s"
                      % (name, w["blind"], w["a25"], w["lsm_tb"],
                         V.fmt3(w["lsm_tb-blind"])))
        print("## %s: by target" % split)
        for name, y in r["lsm"].items():
            print("  %-13s " % name + "  ".join(
                t + " " + " ".join("%s %.2f" % kv for kv in q.items())
                for t, q in y["psnr_by_target"].items()))
        Z = full_scenes(C, tabs, sl, W)
        if lam is None:
            lam, mu, r["val_grid"] = fit(C, Z, W)
            res["lam"], res["mu"] = lam, mu
            print("## potts fitted on val: lam %g mu %g" % (lam, mu))
        r["block"] = blocks(C, Z, W, lam, mu)
        for part, title in (("all", "all slices"), ("in", "displaced slices"),
                            ("out", "the other slices"), ("t1", "T1 displaced, all slices")):
            print("## %s: block displaced, PSNR, %s" % (split, title))
            print("  %-9s " % "scene" + " ".join("%7s" % x for x in B.ORDER))
            for name, x in r["block"].items():
                if "psnr_" + part in x:
                    print("  %-9s " % name + " ".join("%7.3f" % x["psnr_" + part][o]
                                                      for o in B.ORDER))
        print("## %s: block displaced, right picks, displaced / other slices" % split)
        for name, x in r["block"].items():
            print("  %-9s " % name + "  ".join("%s %s/%s" % (o, *[
                "  -  " if v is None else "%.3f" % v for v in x["acc"][o][1:]])
                for o in ("slice", "whole", "potts")))
        print("## %s: block displaced, differences" % split)
        for name, x in r["block"].items():
            print("  %-9s " % name + "  ".join("%s %s" % (k, V.fmt3(x[k])) for k in
                  ("lsm_tb-potts", "lsm_tb-potts_t1", "lsm_tb-whole", "lsm_tb-primary",
                   "potts-a25")))
        if split == "test" and a.example:
            M = json.loads(Path(a.example).read_text())
            r["example"] = example(C, sl, subjects, M, runs)
            print("## example item: " + json.dumps(r["example"]))
        res[split] = r
    t = res["test"]
    acc = {n: t["whole"][n]["acc"] for n in FULL[:4]}
    hit = [n for n, x in t["block"].items() if 0 < x["f"] <= 0.5
           and x["lsm_tb-potts"][0] >= 0.1 and x["lsm_tb-potts"][1] > 0]
    res["criteria"] = {"a": bool(min(acc.values()) >= 0.98), "b": bool(hit), "b_scenes": hit}
    print("\nCRITERIA (a) %s %s  (b) %s %s" % (
        res["criteria"]["a"], " ".join("%s %.4f" % kv for kv in acc.items()),
        res["criteria"]["b"], " ".join(hit)))
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    print("\nFULL_MI_OK")


if __name__ == "__main__":
    main()
