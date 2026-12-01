"""Severity calibration table on REAL slices (numpy only, CPU, ~1 min).

For every artifact family, prints the mean brain-masked RMSE between the
corrupted and the clean source slice over a severity grid, averaged over
subjects x slices x the three contrasts x random draws. Motion is printed
as configured (with its severity warp), unwarped, and with a refit of the
warp from the current sample, so the calibration can be checked on slices
other than the ones it was fitted on (--split train).

    python scripts/calibrate_corruptions.py [--subjects 6] [--slices 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import corruptions as C  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--subjects", type=int, default=6)
p.add_argument("--slices", type=int, default=5)
p.add_argument("--draws", type=int, default=3)
p.add_argument("--slices-dir", default=str(ROOT / "data" / "slices"))
p.add_argument("--split", default="val", choices=["train", "val"])
p.add_argument("--phantom", action="store_true",
               help="use the synthetic phantom (off-pod check only)")
a = p.parse_args()

GRID = [0.1, 0.2, 1 / 3, 0.5, 2 / 3, 0.85, 1.0]
slices = []
if a.phantom:
    slices = [C._phantom(np.random.default_rng(i)) for i in range(3)]
else:
    subjects = [ln.strip() for ln in open(ROOT / "splits" / f"{a.split}.txt")
                if ln.strip()][:a.subjects]
    for sid in subjects:
        with np.load(f"{a.slices_dir}/{sid}.npz") as d:
            for c in ("t1", "t2", "pd"):
                st = d[c]
                for i in np.linspace(0.15, 0.85, a.slices):
                    slices.append(st[int(i * (st.shape[0] - 1))]
                                  .astype(np.float32))
print(f"{len(slices)} slices, {a.draws} draws each; values = mean brain "
      f"RMSE in z-score units (levels: mild 0.33, moderate 0.67, severe 1.0)")


def table(artifact):
    row = []
    for sev in GRID:
        errs = []
        for j, x in enumerate(slices):
            brain = x > C.background_value(x) + C.MASK_MARGIN
            if brain.sum() < 500:
                continue
            for r in range(a.draws):
                y = C.corrupt(x, artifact, sev, np.random.default_rng([9, j, r]))
                errs.append(np.sqrt(((y - x) ** 2)[brain].mean()))
        row.append(float(np.mean(errs)))
    return row


def show(label, row):
    lvl = [row[GRID.index(1 / 3)], row[GRID.index(2 / 3)], row[-1]]
    # 1.0 = perfectly even spacing of the three levels (mild = severe / 3)
    even = (lvl[0] / lvl[2]) / (1 / 3)
    print(f"{label:28s} " + " ".join(f"{v:6.3f}" for v in row)
          + f"   mild/severe {lvl[0]/lvl[2]:.2f} (evenness {even:.2f})")


print(f"{'severity':28s} " + " ".join(f"{s:6.2f}" for s in GRID))
for art in ("rician", "bias", "ghosting"):
    show(art, table(art))
show(f"motion (configured: {C.MOTION_BAND} ref_min={C.MOTION_REF_MIN:.2f}, "
     f"warp {'on' if C.MOTION_WARP else 'off'})"[:28], table("motion"))
warp, C.MOTION_WARP = C.MOTION_WARP, None
raw = table("motion")
show("motion unwarped (u = s)", raw)
C.MOTION_WARP = warp
# refit suggestion from THIS sample: internal u giving RMSE linear in s
u = np.array([0.0] + GRID)
e = np.array([0.0] + raw)
nominal = np.linspace(0.0, 1.0, 11)
fit = np.interp(nominal * e[-1], e, u)
print("refit MOTION_WARP from this sample: ("
      + ", ".join(f"{v:.3f}" for v in fit) + ")")
