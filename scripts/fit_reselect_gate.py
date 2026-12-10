"""A stricter re-selection gate for the hybrid: fit on validation, report on test.

Inputs per split (runs/): ctx_<split>_hyb.json / .npz from
``eval_ctx.py --runs nafnet32_ctx3_anchor_seed0:a25 --hybrid a25 --tag _hyb``
(per-item PSNRs of a25 and of the hybrid a25h for both anchors, LOSO, MI
pick) and mi_margin_<split>.npz from scripts/mi_margin.py (per-item NMI of
every candidate slice, both anchors). numpy only.

Per item and anchor (good: anchor = 1 - k; bad: anchor = k), the MI margin
is d = NMI[pick] - NMI[centre slice]: how much better the re-selected slice
matches the anchor than the slice the source was acquired at (0 when the
pick is the centre, where the hybrid equals a25 exactly).

Gate family G(t, delta): re-select (use a25h, else a25) iff loso > t and
d >= delta. t = -inf / delta = 0 switch a part off: G(-inf, 0) is the
ungated hybrid, G(tau, 0) the LOSO-gated hybrid of eval_ctx (gate_hyb).
Policy PSNR as in eval_ctx: misalignment conditions use the good anchor,
the other conditions average the two anchors.

Selection, fixed before looking at validation:
  primary    G(t, delta) maximising the equal-weight mean, over the 15
             validation conditions, of the policy's mean PSNR;
  safe       the same, restricted to gates whose validation PSNR is at most
             0.10 dB below a25 in every condition;
  loso-only  best G(t, 0); margin-only  best G(-inf, delta) (same rule).
Grid: t in {-inf, tau} and the 2..98% quantiles (step 2) of validation LOSO
(all conditions pooled); delta in {0} and the 2..98% quantiles of the
positive validation margins (pooled, both anchors).

Checks: items, k, shift, target and subject agree between the two files;
argmax(nmi_good) - Wmi equals the run's mi_pick; a25, hyb and gate_hyb
recomputed from the npz equal the run's JSON.

    python scripts/fit_reselect_gate.py --out results/v2/hybrid_gate2.txt

Another seed (eval_ctx --tag _hyb_s1, same items, so the MI margins of
seed 0 are reused): --tag _hyb_s1 --mi-runs <dir of mi_margin_*.npz>.
--fixed T,DELTA also reports a gate fixed in advance (e.g. seed 0's).

    python scripts/fit_reselect_gate.py --tag _hyb_s1 \
        --fixed 0.22185763120651247,0.0042504072189331055 \
        --out runs/hybrid_gate2_seed1.txt --json-out runs/hybrid_gate2_seed1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAFE_DB = 0.10


def boot_ci(d, subj, n_boot=2000, seed=0):
    """Copy of eval_anchor.boot_ci: item-weighted mean with a
    subject-cluster bootstrap 95% CI."""
    us, inv = np.unique(subj, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv).astype(float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(us), size=(n_boot, len(us)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), \
        float(np.percentile(bs, 97.5))


def load(split, runs, tag="_hyb", mi_runs=None):
    J = json.loads((runs / f"ctx_{split}{tag}.json").read_text())
    H = np.load(runs / f"ctx_{split}{tag}.npz")
    M = np.load((mi_runs or runs) / f"mi_margin_{split}.npz")
    Wmi = int(M["Wmi"])
    assert Wmi == int(J["mi_W"]), (Wmi, J["mi_W"])
    tau = float(J["tau"])
    C, checks = {}, {}
    for name, res in J["conditions"].items():
        key = name.replace("/", "_")
        h = {f.split("|", 1)[1]: H[f] for f in H.files
             if f.split("|", 1)[0] == key}
        m = {f.split("|", 1)[1]: M[f] for f in M.files
             if "|" in f and f.split("|", 1)[0] == key}
        n = len(h["loso"])
        assert len(m["nmi_good"]) == n, (name, n, len(m["nmi_good"]))
        for a in ("k", "shift", "target", "subj"):
            assert np.allclose(h[a].astype(float), m[a].astype(float),
                               atol=1e-4), (name, a)
        ar = np.arange(n)
        pg, pb = m["nmi_good"].argmax(1), m["nmi_bad"].argmax(1)
        dg = m["nmi_good"][ar, pg] - m["nmi_good"][:, Wmi]
        db = m["nmi_bad"][ar, pb] - m["nmi_bad"][:, Wmi]
        mis = name.startswith("misalign")
        c = {"mis": mis, "loso": h["loso"].astype(float), "dg": dg, "db": db,
             "ag": h["psnr_a25_good"], "ab": h["psnr_a25_bad"],
             "hg": h["psnr_a25h_good"], "hb": h["psnr_a25h_bad"],
             "subj": h["subj"], "n": n}
        mi_blind = h["psnr_mi_good"] if mis else \
            0.5 * (h["psnr_mi_good"] + h["psnr_mi_bad"])
        c["gate_mi"] = np.where(c["loso"] > tau, mi_blind, h["psnr_blind"])
        c["oracle_true"] = h["psnr_or_true"]
        c["a25"] = policy(c, -np.inf, np.inf)
        c["hyb"] = policy(c, -np.inf, 0.0)
        c["gate_hyb"] = policy(c, tau, 0.0)
        checks[name] = {
            "pick_agree": float((pg - Wmi == h["mi_pick"]).mean()),
            "json_maxdiff": max(abs(float(c[a].mean()) - res[a])
                                for a in ("a25", "hyb", "gate_hyb"))}
        C[name] = c
    return C, tau, checks


def policy(c, t, delta):
    """Per-item PSNR of G(t, delta) (delta = inf: never re-select)."""
    sg = (c["loso"] > t) & (c["dg"] >= delta)
    p = np.where(sg, c["hg"], c["ag"])
    if c["mis"]:
        return p
    sb = (c["loso"] > t) & (c["db"] >= delta)
    return 0.5 * (p + np.where(sb, c["hb"], c["ab"]))


def resel_rate(c, t, delta):
    return float(((c["loso"] > t) & (c["dg"] >= delta)
                  & (c["dg"] > 0)).mean())


def grid_gains(C, T, D):
    """G[cond, t, delta]: mean PSNR of G(t, delta) minus a25, per
    condition (validation)."""
    out = np.zeros((len(C), len(T), len(D)))
    for ci, c in enumerate(C.values()):
        parts = [("g", 1.0 if c["mis"] else 0.5)]
        if not c["mis"]:
            parts.append(("b", 0.5))
        for s, wgt in parts:
            u = (c["h" + s] - c["a" + s]).astype(float)
            B = (c["d" + s][None, :] >= D[:, None]).astype(float)   # (D, n)
            for ti, t in enumerate(T):
                out[ci, ti] += wgt * (B @ (u * (c["loso"] > t))) / c["n"]
    return out


def fmt_row(name, vals, w=10):
    return f"{name:13s}" + "".join(f"{v:{w}.3f}" for v in vals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=None)
    p.add_argument("--json-out", default=None)
    p.add_argument("--tag", default="_hyb")
    p.add_argument("--mi-runs", default=None)
    p.add_argument("--fixed", default=None,
                   help="T,DELTA of a gate fixed in advance, reported as 'fixed'")
    args = p.parse_args()
    runs = Path(args.runs)
    mi_runs = Path(args.mi_runs) if args.mi_runs else None
    V, tau, chk_v = load("val", runs, args.tag, mi_runs)
    T_, tau_t, chk_t = load("test", runs, args.tag, mi_runs)
    assert abs(tau - tau_t) < 1e-9
    names = list(V)
    assert names == list(T_)

    q = np.arange(0.02, 0.981, 0.02)
    lo_all = np.concatenate([c["loso"] for c in V.values()])
    d_all = np.concatenate([np.concatenate([c["dg"], c["db"]])
                            for c in V.values()])
    T = np.unique(np.concatenate([[-np.inf, tau], np.quantile(lo_all, q)]))
    D = np.unique(np.concatenate([[0.0],
                                  np.quantile(d_all[d_all > 0], q)]))
    G = grid_gains(V, T, D)                    # (cond, t, delta) vs a25
    base = np.array([V[n]["a25"].mean() for n in names])
    obj = (G + base[:, None, None]).mean(0)    # equal-weight mean PSNR
    worst = G.min(0)

    def best(mask):
        o = np.where(mask, obj, -np.inf)
        i, j = np.unravel_index(np.argmax(o), o.shape)
        return float(T[i]), float(D[j]), float(o[i, j])

    full = np.ones_like(obj, bool)
    sel = {"primary": best(full),
           "safe": best(worst >= -SAFE_DB),
           "loso_only": best(np.zeros_like(full) | (D == 0)[None, :]),
           "margin_only": best(np.zeros_like(full) | (T == -np.inf)[:, None])}
    if args.fixed:
        ft, fd = (float(v) for v in args.fixed.split(","))
        sel["fixed"] = (ft, fd, float(np.mean(
            [policy(V[n], ft, fd).mean() for n in names])))
    ti, = np.where(T == tau)
    ref = {"a25": float(base.mean()), "hyb": float(obj[0, 0]),
           "gate_hyb": float(obj[ti[0], 0])}

    L = []
    nsub = {s: len(np.unique(np.concatenate([c["subj"] for c in C.values()])))
            for s, C in (("val", V), ("test", T_))}
    L.append("# Stricter re-selection gate for the hybrid (MI reselection -> "
             f"a25). Fit on val ({nsub['val']} subjects), reported on test "
             f"({nsub['test']}).")
    L.append(f"# G(t, delta): re-select iff loso > t and MI margin "
             f"NMI[pick]-NMI[centre] >= delta. tau = {tau:.4f}. Grid "
             f"{len(T)} t x {len(D)} delta.")
    L.append("# Rule (fixed before looking): max equal-weight mean PSNR over "
             "the 15 val conditions; 'safe': same, every val condition "
             f">= a25 - {SAFE_DB:.2f} dB.")
    L.append("# Checks: MI pick agreement min val "
             f"{min(c['pick_agree'] for c in chk_v.values()):.4f} test "
             f"{min(c['pick_agree'] for c in chk_t.values()):.4f}; "
             "|recomputed - JSON| max val "
             f"{max(c['json_maxdiff'] for c in chk_v.values()):.1e} test "
             f"{max(c['json_maxdiff'] for c in chk_t.values()):.1e}")
    L.append("## Val objective (equal-weight mean PSNR, 15 conditions)")
    L.append(f"  a25 {ref['a25']:.3f}  hyb {ref['hyb']:.3f}  gate_hyb "
             f"{ref['gate_hyb']:.3f}")
    for k, (t, d, o) in sel.items():
        L.append(f"  {k:11s} t {t:8.4f}  delta {d:.5f}  objective {o:.3f}")

    cols = ["a25", "gate_hyb", "hyb", "primary", "safe", "loso_only",
            "margin_only"] + (["fixed"] if args.fixed else [])
    out_json = {"tau": tau, "selected": {k: {"t": v[0], "delta": v[1],
                                             "val_objective": v[2]}
                                         for k, v in sel.items()},
                "val_reference": ref, "checks": {"val": chk_v,
                                                 "test": chk_t},
                "splits": {}}
    for split, C in (("val", V), ("test", T_)):
        pol = {}
        for n, c in C.items():
            pol[n] = {a: c[a] for a in ("a25", "gate_hyb", "hyb", "gate_mi",
                                        "oracle_true")}
            for k, (t, d, _) in sel.items():
                pol[n][k] = policy(c, t, d)
        L.append(f"## {split}: PSNR (dB); resel = share of items re-selected "
                 "by 'primary' (good anchor)")
        L.append(f"{'cond':13s}" + "".join(
            f"{a.replace('margin_', 'marg_'):>10s}" for a in cols)
            + f"{'resel':>10s}")
        sj = {}
        for n, c in C.items():
            t, d, _ = sel["primary"]
            vals = [float(pol[n][a].mean()) for a in cols]
            L.append(fmt_row(n.replace("misalign_f", "f")
                             .replace("misalign", "m"),
                             vals + [resel_rate(c, t, d)]))
            sj[n] = {a: v for a, v in zip(cols, vals)}
            sj[n]["resel_primary"] = resel_rate(c, t, d)
        L.append(fmt_row("mean(15)", [np.mean([sj[n][a] for n in C])
                                      for a in cols]))
        out_json["splits"][split] = {"psnr": sj}
        if split != "test":
            continue
        diffs = [("primary", "a25"), ("primary", "gate_hyb"),
                 ("primary", "hyb"), ("primary", "gate_mi"),
                 ("primary", "oracle_true"), ("safe", "a25"),
                 ("safe", "gate_hyb")]
        if args.fixed:
            diffs += [("fixed", "a25"), ("fixed", "oracle_true"),
                      ("fixed", "primary")]
        dj = {}
        for a, b in diffs:
            L.append(f"## test {a}-{b}: mean [95% subject-cluster "
                     "bootstrap CI]")
            for n, c in C.items():
                m, lo, hi = boot_ci(pol[n][a] - pol[n][b], c["subj"])
                star = "*" if lo > 0 or hi < 0 else " "
                lab = n.replace("misalign_f", "f").replace("misalign", "m")
                L.append(f"  {lab:12s} {m:+.2f} [{lo:+.2f},{hi:+.2f}]{star}")
                dj.setdefault(f"{a}-{b}", {})[n] = [m, lo, hi]
        out_json["splits"]["test"]["diff"] = dj
    text = "\n".join(L) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out_json, indent=1))


if __name__ == "__main__":
    main()
