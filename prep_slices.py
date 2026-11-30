"""IXI cross-contrast data preparation (CPU stage).

Pipeline per subject (subjects present in all of T1/T2/PD):
  1. Affine-register T2 and PD to the subject's T1 (SimpleITK, multi-
     resolution Mattes MI), resample all to the T1 grid. A do-no-harm guard
     compares the registered resample against the header-aligned (identity)
     resample by masked T1-contrast NMI and keeps whichever scores higher,
     so registration can never degrade a subject that was already aligned.
  2. Brain mask from T1 (percentile threshold + largest component + closing;
     the DESIGN.md's "simple Otsu/morphology mask" slot).
  3. Per-volume intensity z-score inside the mask.
  4. Extract axial slices (middle 60% of the volume) at 256x256, save as
     float16 .npy stacks per subject: data/slices/<subject>.npz with
     arrays t1/t2/pd of shape (n_slices, 256, 256).
  5. Subject-level split (70/10/20, stratified by acquisition site parsed
     from the filename) written to splits/{train,val,test}.txt, plus a
     held-out-site split (site 'IOP' held out) for the robustness table.

Registration failures are excluded and logged to splits/excluded.json — the
count goes in the paper. The failure check is the masked T1-T2 normalized
mutual information (NMI) of the final resample, floor NMI_FLOOR. Per-subject
QC (NMI, Pearson corr for reference, which resample the guard chose) is
written to splits/qc.json.

REVISION 2026-11-30 (data-prep run; see run report):
  The original single-resolution rigid (Euler3D) registration stopped after
  ~9 iterations at poor optima and could *reduce* alignment (e.g. IXI002
  masked T1-T2 corr 0.38 at header alignment -> 0.23 after registration),
  and the original exclusion check (masked Pearson corr < 0.3) proved to
  measure scanner/contrast properties, not registration failure: a census
  over all 576 subjects at header alignment showed it would exclude 28% of
  all subjects and 49% of the Guys site (vs 3% HH, 0% IOP), i.e. a strongly
  site-biased filter that would poison the site-stratified splits. Changes:
  (a) registration -> canonical multi-resolution affine recipe (shrink
  [4,2,1], smoothing sigmas [2,1,0] in physical units, optimizer scales
  from physical shift), matching DESIGN.md's "affine-register";
  (b) do-no-harm NMI guard vs the identity resample;
  (c) exclusion check -> NMI floor 0.03 (census: observed identity-NMI
  minimum over 576 subjects is 0.039, median ~0.12-0.18 by site, so the
  floor catches only catastrophic failures such as corrupt/mismatched
  volumes, NMI ~ 0).

Requires: nibabel, SimpleITK, numpy, scipy. Run after the IXI tars are
extracted to data/raw/IXI-{T1,T2,PD}/.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "slices"
SPLIT_DIR = ROOT / "splits"

SITE_RE = re.compile(r"IXI\d+-(HH|Guys|IOP)-")
NMI_FLOOR = 0.03


def subject_id(fname: str) -> str:
    m = re.match(r"(IXI\d+)", fname)
    return m.group(1) if m else fname


def site_of(fname: str) -> str:
    m = SITE_RE.search(fname)
    return m.group(1) if m else "UNK"


def find_volumes(modality: str) -> dict:
    vols = {}
    for p in (RAW / f"IXI-{modality}").rglob("*.nii.gz"):
        vols[subject_id(p.name)] = p
    return vols


def nmi_sampled(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """Normalized mutual information (2*MI/(H_a+H_b)) from a 2D histogram."""
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / h.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(2 * mi / (ha + hb))


def main() -> None:
    import nibabel as nib
    import SimpleITK as sitk
    from scipy import ndimage

    t1s, t2s, pds = find_volumes("T1"), find_volumes("T2"), find_volumes("PD")
    subjects = sorted(set(t1s) & set(t2s) & set(pds))
    print(f"subjects with all 3 contrasts: {len(subjects)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    def load_sitk(path):
        return sitk.ReadImage(str(path), sitk.sitkFloat32)

    def register_to(fixed, moving):
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(sitk.CenteredTransformInitializer(
            fixed, moving, sitk.AffineTransform(3), False))
        reg.SetInterpolator(sitk.sitkLinear)
        tx = reg.Execute(fixed, moving)
        return sitk.Resample(moving, fixed, tx, sitk.sitkLinear, 0.0)

    def brain_mask(t1_arr):
        thr = np.percentile(t1_arr[t1_arr > 0], 30)
        m = t1_arr > max(thr, 1e-6)
        m = ndimage.binary_closing(m, iterations=2)
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            m = lab == (int(np.argmax(sizes)) + 1)
        return ndimage.binary_fill_holes(m)

    excluded, kept, qc = [], [], {}
    for i, sid in enumerate(subjects):
        out_path = OUT / f"{sid}.npz"
        if out_path.exists():
            kept.append(sid)
            continue
        fixed = load_sitk(t1s[sid])
        t2_img, pd_img = load_sitk(t2s[sid]), load_sitk(pds[sid])
        try:
            t2r = register_to(fixed, t2_img)
            pdr = register_to(fixed, pd_img)
        except Exception as e:  # registration crash
            excluded.append({"subject": sid, "reason": f"registration error: {e}"})
            continue

        def arr(img):
            return sitk.GetArrayFromImage(img).astype(np.float32)

        t1 = arr(fixed)
        mask = brain_mask(t1)
        # sampled masked voxels for the similarity checks (fixed seed)
        flat = np.flatnonzero(mask)
        rng = np.random.default_rng(0)
        idx = rng.choice(flat, size=min(60000, flat.size), replace=False)
        a = t1.ravel()[idx]

        def pick(registered, moving_img):
            """Do-no-harm guard: keep the resample (registered vs identity
            header alignment) with the higher masked NMI against T1."""
            reg_a = arr(registered)
            id_a = arr(sitk.Resample(moving_img, fixed, sitk.Transform(),
                                     sitk.sitkLinear, 0.0))
            nmi_reg = nmi_sampled(a, reg_a.ravel()[idx])
            nmi_id = nmi_sampled(a, id_a.ravel()[idx])
            if nmi_reg >= nmi_id:
                return reg_a, nmi_reg, "registered"
            return id_a, nmi_id, "identity"

        t2, nmi_t2, src_t2 = pick(t2r, t2_img)
        pd, nmi_pd, src_pd = pick(pdr, pd_img)
        # registration sanity: NMI of the final T1/T2 pairing
        if nmi_t2 < NMI_FLOOR:
            excluded.append({"subject": sid,
                             "reason": f"low T1-T2 NMI {nmi_t2:.3f}"})
            continue
        b = t2.ravel()[idx]
        qc[sid] = {"site": site_of(t1s[sid].name),
                   "nmi_t2": round(nmi_t2, 4), "nmi_pd": round(nmi_pd, 4),
                   "corr_t2": round(float(np.corrcoef(a, b)[0, 1]), 4),
                   "t2_source": src_t2, "pd_source": src_pd}

        def norm(v):
            mu, sd = v[mask].mean(), v[mask].std() + 1e-6
            return ((v - mu) / sd).astype(np.float32)

        t1, t2, pd = norm(t1), norm(t2), norm(pd)
        d = t1.shape[0]
        lo, hi = int(d * 0.2), int(d * 0.8)

        def slices(v):
            s = v[lo:hi]
            # center-crop / pad each slice to 256x256
            out = np.zeros((s.shape[0], 256, 256), dtype=np.float16)
            h, w = s.shape[1], s.shape[2]
            y0, x0 = max(0, (256 - h) // 2), max(0, (256 - w) // 2)
            ys, xs = max(0, (h - 256) // 2), max(0, (w - 256) // 2)
            hh, ww = min(h, 256), min(w, 256)
            out[:, y0:y0 + hh, x0:x0 + ww] = s[:, ys:ys + hh, xs:xs + ww]
            return out

        np.savez_compressed(out_path, t1=slices(t1), t2=slices(t2), pd=slices(pd),
                            site=site_of(t1s[sid].name))
        kept.append(sid)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(subjects)} done, kept {len(kept)}", flush=True)

    # subject-level split, stratified by site
    rng = np.random.default_rng(0)
    by_site = {}
    for sid in kept:
        by_site.setdefault(site_of(t1s[sid].name), []).append(sid)
    split = {"train": [], "val": [], "test": []}
    for site, ids in sorted(by_site.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        split["train"] += ids[: int(0.7 * n)]
        split["val"] += ids[int(0.7 * n): int(0.8 * n)]
        split["test"] += ids[int(0.8 * n):]
    SPLIT_DIR.mkdir(exist_ok=True)
    for k, v in split.items():
        (SPLIT_DIR / f"{k}.txt").write_text("\n".join(sorted(v)) + "\n")
    held_out = [s for s in kept if site_of(t1s[s].name) == "IOP"]
    (SPLIT_DIR / "test_heldout_site_IOP.txt").write_text("\n".join(sorted(held_out)) + "\n")
    with open(SPLIT_DIR / "excluded.json", "w") as f:
        json.dump(excluded, f, indent=1)
    with open(SPLIT_DIR / "qc.json", "w") as f:
        json.dump(qc, f, indent=1)
    print({k: len(v) for k, v in split.items()},
          "held-out IOP:", len(held_out), "excluded:", len(excluded))


if __name__ == "__main__":
    main()
