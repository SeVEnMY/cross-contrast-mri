"""Census of the residual through-plane offset between T1 and the PD/T2
dual-echo pair in the prepared IXI stacks (data/slices), all subjects.

For each subject and contrast pair (a, b) the offset d (in slices) is the
shift of b along the slice axis that maximises the volume-level normalised
mutual information (H(a)+H(b))/H(a,b) between a and b, over a's
foreground, on a fixed set of interior slices. NMI is evaluated at integer
shifts k = -3..3 only (no interpolation) and d is the vertex of the parabola
through the best k and its two neighbours. (An earlier version searched
fractional shifts with linear interpolation; the interpolation smooths b,
which raises NMI, so its estimates were pulled towards +-0.5 slice: see
scripts/diag/zshift_bias.py.) d > 0: slice i of a matches position i + d of
b (the sign the MI slice picks in eval_ctx.py report for anchor = a, other =
b). |d| = 3 means the search hit its edge.

Pairs: t1->pd, t1->t2 (the question) and pd->t2 (control: one acquisition,
should be ~0). Output: runs/t1_offset_census.csv (per subject, with site
and which resample the preprocessing guard kept, from splits/qc.json) and
runs/t1_offset_census.txt (summary by site x registration source).

    python scripts/t1_offset_census.py --workers 10
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = 64
PAIRS = (("t1", "pd"), ("t1", "t2"), ("pd", "t2"))
EDGE = 3          # interior slices only, so every shift uses the same set
STRIDE = 2        # in-plane subsampling for speed


def quantise(v, m):
    lo, hi = np.percentile(v[m], [1, 99])
    return np.clip(((v - lo) / (hi - lo + 1e-6) * (NB - 1)).round(),
                   0, NB - 1).astype(np.int64)


def nmi(qa, qb):
    j = np.bincount(qa * NB + qb, minlength=NB * NB).astype(np.float64)
    p = j / j.sum()
    pa, pb = p.reshape(NB, NB).sum(1), p.reshape(NB, NB).sum(0)

    def h(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()

    return (h(pa) + h(pb)) / h(p)


def shifted(vol, d):
    n = vol.shape[0]
    pos = np.clip(np.arange(EDGE, n - EDGE) + d, 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    f = (pos - lo)[:, None, None]
    return (1 - f) * vol[lo] + f * vol[hi]


def best_shift(a, b, m):
    qa = quantise(a, m)[m]

    def score(k):
        return nmi(qa, quantise(shifted(b, k), m)[m])

    ks = np.arange(-EDGE, EDGE + 1)
    s = np.array([score(int(k)) for k in ks])
    i = int(np.argmax(s))
    d = float(ks[i])
    if 0 < i < len(ks) - 1:
        den = s[i - 1] - 2 * s[i] + s[i + 1]
        if den < 0:
            d += float(np.clip(0.5 * (s[i - 1] - s[i + 1]) / den, -0.5, 0.5))
    return d, float(s[i]), float(s[EDGE])


SLICES = ROOT / "data/slices"


def one(sid):
    with np.load(SLICES / f"{sid}.npz") as z:
        vols = {c: z[c][:, ::STRIDE, ::STRIDE].astype(np.float32)
                for c in ("t1", "t2", "pd")}
    out = {"subject": sid, "n_slices": vols["t1"].shape[0]}
    for a, b in PAIRS:
        va = vols[a][EDGE:vols[a].shape[0] - EDGE]
        corners = np.concatenate([va[:, :8, :8].ravel(), va[:, -8:, -8:].ravel()])
        m = va > np.median(corners) + 0.3
        d, n_best, n0 = best_shift(va, vols[b], m)
        out[f"d_{a}_{b}"] = round(d, 3)
        out[f"nmi_gain_{a}_{b}"] = round(n_best - n0, 5)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--slices-dir", default="data/slices")
    p.add_argument("--subjects", default=None, help="comma list")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    global SLICES
    SLICES = ROOT / args.slices_dir
    qc = json.loads((ROOT / "splits/qc.json").read_text())
    have = {f.stem for f in SLICES.glob("*.npz")}
    subs = sorted(s for s in qc if s in have)[:args.limit]
    if args.subjects:
        subs = [s for s in args.subjects.split(",") if s in have]
    split = {}
    for name in ("train", "val", "test"):
        for s in (ROOT / f"splits/{name}.txt").read_text().split():
            split[s] = name
    with Pool(args.workers) as pool:
        rows = pool.map(one, subs, chunksize=4)
    for r in rows:
        q = qc[r["subject"]]
        r.update(site=q["site"], t2_source=q["t2_source"],
                 pd_source=q["pd_source"], split=split.get(r["subject"], "-"))
    out = ROOT / f"runs/t1_offset_census{args.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"{len(rows)} subjects; offsets in slices (d>0: slice i of the "
             f"first contrast matches i+d of the second)"]

    def summ(tag, sel):
        if not sel:
            return
        for a, b in PAIRS:
            d = np.array([r[f"d_{a}_{b}"] for r in sel])
            lines.append(
                f"{tag:34s} n {len(sel):3d} {a}->{b}: median {np.median(d):+.2f}"
                f" mean {d.mean():+.2f} sd {d.std():.2f} |d|>0.25 "
                f"{np.mean(np.abs(d) > 0.25):.2f} |d|>0.5 "
                f"{np.mean(np.abs(d) > 0.5):.2f} |d|>1 {np.mean(np.abs(d) > 1):.2f}")

    summ("all", rows)
    for site in sorted({r["site"] for r in rows}):
        for src in ("identity", "registered"):
            sel = [r for r in rows if r["site"] == site and r["pd_source"] == src]
            summ(f"site {site}, pd {src}", sel)
    (ROOT / f"runs/t1_offset_census{args.tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
