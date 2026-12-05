"""IXI cross-contrast data preparation, v2 (CPU stage).

Why v2: a census of the v1 stacks (scripts/t1_offset_census.py,
results/data_qc/t1_offset_census.txt) found a residual through-plane offset
between T1 and the PD/T2 pair in most header-aligned Guys/HH subjects
(about +0.9 slice by the unbiased integer-shift estimator; the first census
reported +0.4 because its interpolated search was pulled towards 0.5 slice,
see scripts/diag/zshift_bias.py), and offsets of more than a slice (including between PD
and T2) in the 14% of subjects where v1's separate T2 and PD affine
registrations were kept. v1 registered T2 and PD to T1 independently,
which can break the exact dual-echo geometry PD and T2 share.

v2, per subject (the v1 subject list and splits are kept unchanged; the
T1 grid, mask, normalisation and slicing are identical to v1, so T1 arrays
are unchanged):
  1. One transform for the dual-echo pair: rigid (Euler3D) registration of
     PD to T1 (Mattes MI, multi-resolution [4,2,1], regular-step gradient
     descent, T1 brain mask as fixed mask), initialised at header alignment.
  2. Through-plane offset d of each resample along the T1 slice axis: NMI
     between T1 and the resampled PD at integer shifts -4..4 only (no
     interpolation, which biases a fractional search), parabola vertex
     through the best shift and its neighbours.
  3. Candidates: identity+z (header alignment composed with a physical
     translation of d slices along that axis), rigid, rigid+z. Each final
     resample is measured again (d_check, and NMI at zero shift).
  4. Guard: among candidates with |d_check| <= 0.3 keep the one with the
     highest NMI at zero shift (ties within 0.002 prefer rigid, then
     rigid+z); if none qualifies, the smallest |d_check|.
  5. Resample PD *and T2* once, with the same final transform.
QC per subject (choice, d, NMIs, rigid parameters) -> splits/qc_v2.json.
Output: data/slices_v2/<subject>.npz (t1/t2/pd float16 (n,256,256), site).

    python prep_slices_v2.py --workers 16 [--limit 4]
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "slices_v2"
SPLIT_DIR = ROOT / "splits"
SITE_RE = re.compile(r"IXI\d+-(HH|Guys|IOP)-")
NB = 64


def subject_id(fname):
    m = re.match(r"(IXI\d+)", fname)
    return m.group(1) if m else fname


def site_of(fname):
    m = SITE_RE.search(fname)
    return m.group(1) if m else "UNK"


def find_volumes(modality):
    return {subject_id(p.name): p
            for p in (RAW / f"IXI-{modality}").rglob("*.nii.gz")}


def brain_mask(t1_arr):
    from scipy import ndimage
    thr = np.percentile(t1_arr[t1_arr > 0], 30)
    m = t1_arr > max(thr, 1e-6)
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(m)


def quantise(v, m):
    lo, hi = np.percentile(v[m], [1, 99])
    return np.clip(((v - lo) / (hi - lo + 1e-6) * (NB - 1)).round(),
                   0, NB - 1).astype(np.int64)


def nmi_q(qa, qb):
    j = np.bincount(qa * NB + qb, minlength=NB * NB).astype(np.float64)
    p = j / j.sum()
    pa, pb = p.reshape(NB, NB).sum(1), p.reshape(NB, NB).sum(0)

    def h(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()

    return float((h(pa) + h(pb)) / h(p))


def zshift(vol, d, edge):
    n = vol.shape[0]
    pos = np.clip(np.arange(edge, n - edge) + d, 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    f = (pos - lo)[:, None, None]
    return (1 - f) * vol[lo] + f * vol[hi]


def best_z(t1, mov, mask, edge=4, stride=2):
    """Offset d (slices) of ``mov`` along axis 0 maximising NMI with t1:
    NMI at integer shifts only, parabola vertex around the best one.
    Returns (d, NMI at the best integer shift, NMI at zero shift)."""
    a = t1[edge:t1.shape[0] - edge, ::stride, ::stride]
    m = mask[edge:mask.shape[0] - edge, ::stride, ::stride]
    b = mov[:, ::stride, ::stride]
    qa = quantise(a, m)[m]
    ks = np.arange(-edge, edge + 1)
    s = np.array([nmi_q(qa, quantise(zshift(b, int(k), edge), m)[m])
                  for k in ks])
    i = int(np.argmax(s))
    d = float(ks[i])
    if 0 < i < len(ks) - 1:
        den = s[i - 1] - 2 * s[i] + s[i + 1]
        if den < 0:
            d += float(np.clip(0.5 * (s[i - 1] - s[i + 1]) / den, -0.5, 0.5))
    return d, float(s[i]), float(s[edge])


PREF = {"rigid": 0, "rigid_z": 1, "identity_z": 2}


def choose(res):
    ok = [k for k, r in res.items() if abs(r["d_check"]) <= 0.3]
    if not ok:
        return min(res, key=lambda k: abs(res[k]["d_check"]))
    top = max(res[k]["nmi0"] for k in ok)
    return min((k for k in ok if res[k]["nmi0"] >= top - 0.002),
               key=PREF.get)


def one(args):
    sid, paths = args
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

    def load(p):
        return sitk.ReadImage(str(p), sitk.sitkFloat32)

    def arr(img):
        return sitk.GetArrayFromImage(img).astype(np.float32)

    fixed, t2_img, pd_img = load(paths["T1"]), load(paths["T2"]), load(paths["PD"])
    t1 = arr(fixed)
    mask = brain_mask(t1)
    mask_img = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_img.CopyInformation(fixed)
    centre = fixed.TransformContinuousIndexToPhysicalPoint(
        [(s - 1) / 2.0 for s in fixed.GetSize()])
    ident = sitk.Euler3DTransform()
    ident.SetCenter(centre)
    cands = {"identity": ident}
    try:
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.2, seed=0)
        reg.SetMetricFixedMask(mask_img)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1.0, minStep=1e-3, numberOfIterations=200,
            relaxationFactor=0.5)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        rig = sitk.Euler3DTransform()
        rig.SetCenter(centre)
        reg.SetInitialTransform(rig, inPlace=True)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.Execute(fixed, pd_img)
        cands["rigid"] = rig
    except Exception as e:  # keep header alignment
        rig_err = str(e)
    else:
        rig_err = ""

    D = np.array(fixed.GetDirection()).reshape(3, 3)
    u = D[:, 2] * fixed.GetSpacing()[2]      # one slice along the stack axis

    def with_z(tx, d):
        comp = sitk.CompositeTransform(3)
        comp.AddTransform(tx)                # applied second
        comp.AddTransform(sitk.TranslationTransform(3, tuple(d * u)))
        return comp                          # x -> tx(x + d u)

    def measure(tx):
        mov = arr(sitk.Resample(pd_img, fixed, tx, sitk.sitkLinear, 0.0))
        return best_z(t1, mov, mask)

    res, d_raw = {}, {}
    for name, tx in cands.items():
        d, _, n0 = measure(tx)
        d_raw[name] = round(d, 3)
        if name == "rigid":
            res["rigid"] = dict(tx=tx, d=0.0, d_check=d, nmi0=n0)
        txz = with_z(tx, d)
        d_chk, _, n0z = measure(txz)
        res[f"{name}_z"] = dict(tx=txz, d=d, d_check=d_chk, nmi0=n0z)
    choice = choose(res)
    fin = res[choice]
    pd = arr(sitk.Resample(pd_img, fixed, fin["tx"], sitk.sitkLinear, 0.0))
    t2 = arr(sitk.Resample(t2_img, fixed, fin["tx"], sitk.sitkLinear, 0.0))

    def norm(v):
        mu, sd = v[mask].mean(), v[mask].std() + 1e-6
        return ((v - mu) / sd).astype(np.float32)

    t1n, t2n, pdn = norm(t1), norm(t2), norm(pd)
    dz = t1n.shape[0]
    lo, hi = int(dz * 0.2), int(dz * 0.8)

    def slices(v):
        s = v[lo:hi]
        out = np.zeros((s.shape[0], 256, 256), dtype=np.float16)
        h, w = s.shape[1], s.shape[2]
        y0, x0 = max(0, (256 - h) // 2), max(0, (256 - w) // 2)
        ys, xs = max(0, (h - 256) // 2), max(0, (w - 256) // 2)
        hh, ww = min(h, 256), min(w, 256)
        out[:, y0:y0 + hh, x0:x0 + ww] = s[:, ys:ys + hh, xs:xs + ww]
        return out

    site = site_of(Path(paths["T1"]).name)
    np.savez_compressed(OUT / f"{sid}.npz", t1=slices(t1n), t2=slices(t2n),
                        pd=slices(pdn), site=site)
    qc = {"site": site, "choice": choice, "rigid_error": rig_err,
          "d_raw": d_raw}
    for name, r in res.items():
        qc[name] = {k: round(v, 4) for k, v in r.items() if k != "tx"}
    if "rigid" in cands:
        p = cands["rigid"].GetParameters()
        qc["rigid"]["params_rad_mm"] = [round(float(x), 4) for x in p]
    return sid, qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subjects", default=None,
                    help="comma list (default: every subject of the v1 splits)")
    args = ap.parse_args()
    vols = {m: find_volumes(m) for m in ("T1", "T2", "PD")}
    if args.subjects:
        subs = args.subjects.split(",")
    else:
        subs = sorted({s for n in ("train", "val", "test")
                       for s in (SPLIT_DIR / f"{n}.txt").read_text().split()})
    subs = subs[:args.limit]
    missing = [s for s in subs if not all(s in vols[m] for m in vols)]
    assert not missing, f"raw volumes missing for {missing[:5]}"
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, {m: str(vols[m][s]) for m in vols}) for s in subs]
    qc = {}
    with Pool(args.workers) as pool:
        for i, (sid, q) in enumerate(pool.imap_unordered(one, jobs), 1):
            qc[sid] = q
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done", flush=True)
    name = "qc_v2.json" if not args.limit and not args.subjects \
        else "qc_v2_partial.json"
    (SPLIT_DIR / name).write_text(json.dumps(dict(sorted(qc.items())), indent=1))
    ch = [q["choice"] for q in qc.values()]
    dc = np.array([q[q["choice"]]["d_check"] for q in qc.values()])
    print({c: ch.count(c) for c in set(ch)},
          f"final d_check median {np.median(dc):+.3f} "
          f"|d|>0.25 {np.mean(np.abs(dc) > 0.25):.3f} "
          f"|d|>0.5 {np.mean(np.abs(dc) > 0.5):.3f}")


if __name__ == "__main__":
    main()
