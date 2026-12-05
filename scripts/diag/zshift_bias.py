"""Is the fractional-shift NMI search (best_z) biased by interpolation?

For a few subjects: resample PD into T1 space (identity and rigid), then
translate it by known amounts s (slices) along the stack axis and compare
three offset estimates with the expected d0 - s:
  lin   : best_z as in prep_slices_v2 (linear interpolation at fractional d)
  par   : NMI at integer shifts only (no extra interpolation) + parabola
  smooth: best_z after a 1-slice Gaussian blur in z of both volumes
Usage: python scripts/diag/zshift_bias.py IXI012,IXI002
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import prep_slices_v2 as P  # noqa: E402


def par_est(t1, mov, mask, edge=3, stride=2, R=3):
    a = t1[edge:t1.shape[0] - edge, ::stride, ::stride]
    m = mask[edge:mask.shape[0] - edge, ::stride, ::stride]
    b = mov[:, ::stride, ::stride]
    qa = P.quantise(a, m)[m]
    ks = np.arange(-R, R + 1)
    s = np.array([P.nmi_q(qa, P.quantise(P.zshift(b, int(k), edge), m)[m])
                  for k in ks])
    i = int(np.clip(np.argmax(s), 1, len(ks) - 2))
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    den = y0 - 2 * y1 + y2
    off = 0.0 if den == 0 else 0.5 * (y0 - y2) / den
    return float(ks[i] + off), np.round(s - s.max(), 4).tolist()


def main():
    import SimpleITK as sitk
    from scipy import ndimage
    subs = sys.argv[1].split(",")
    vols = {m: P.find_volumes(m) for m in ("T1", "PD")}
    for sid in subs:
        fixed = sitk.ReadImage(str(vols["T1"][sid]), sitk.sitkFloat32)
        pd_img = sitk.ReadImage(str(vols["PD"][sid]), sitk.sitkFloat32)
        t1 = sitk.GetArrayFromImage(fixed).astype(np.float32)
        mask = P.brain_mask(t1)
        D = np.array(fixed.GetDirection()).reshape(3, 3)
        u = D[:, 2] * fixed.GetSpacing()[2]
        print(sid, "size", fixed.GetSize(), "spacing",
              np.round(fixed.GetSpacing(), 3), "pd spacing",
              np.round(pd_img.GetSpacing(), 3), "stack dir", np.round(D[:, 2], 2))
        t1s = ndimage.gaussian_filter1d(t1, 1.0, axis=0)
        for s in (0.0, 0.25, 0.5, 0.75, 1.0):
            tr = sitk.TranslationTransform(3, tuple(s * u))
            mov = sitk.GetArrayFromImage(
                sitk.Resample(pd_img, fixed, tr, sitk.sitkLinear, 0.0))
            lin = P.best_z(t1, mov, mask)[0]
            par, curve = par_est(t1, mov, mask)
            sm = P.best_z(t1s, ndimage.gaussian_filter1d(mov, 1.0, axis=0),
                          mask)[0]
            print(f"  s={s:+.2f} lin {lin:+.2f} par {par:+.2f} "
                  f"smooth {sm:+.2f} int-curve {curve}", flush=True)


if __name__ == "__main__":
    main()
