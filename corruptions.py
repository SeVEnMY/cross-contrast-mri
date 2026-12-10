"""Slice-level online corruption simulation for Task 2 (corrupted-source
synthesis). Pure numpy, so it runs inside DataLoader workers and is
testable without torch.

One *source* contrast of a sample is degraded by one of four artifact
families at a scalar severity ``s`` in (0, 1]:

- ``rician``   magnitude-domain Rician noise (the MONAI ``RandRicianNoise``
               model: sqrt((m + n1)^2 + n2^2)). IXI ships reconstructed
               magnitude images only, so this is the usual magnitude-domain
               approximation, NOT k-space noise.
- ``bias``     smooth multiplicative field exp(order-3 polynomial), the
               TorchIO ``RandomBiasField`` model, with the polynomial
               normalized so severity sets the peak log-gain exactly.
- ``ghosting`` attenuation of every n-th phase-encode line in k-space with
               the centre restored — the TorchIO ``RandomGhosting`` model.
               For an in-plane phase-encode axis the 3D operation is
               separable, so the per-slice version is exactly equivalent.
- ``motion``   k-space lines are assembled from several rigidly moved
               copies of the slice (in-plane rotation + translation), the
               TorchIO ``RandomMotion`` idea restricted to in-plane motion.
               Severity scales the motion amplitude and the share of
               k-space acquired while displaced, through a calibrated warp
               that makes the image error linear in severity.
               This is a slice-FFT APPROXIMATION: through-plane motion and
               3D rotation are not modelled (a paper caveat).

Conventions
- Slices are stored z-scored (per volume, inside the brain mask), so the
  background is a negative constant, not 0. Every artifact is defined on a
  non-negative magnitude image, so we shift by the background value
  (corner median) before corrupting and shift back afterwards. The slice is
  NOT re-normalized after corruption: a corrupted scan's own z-scoring
  would differ slightly (documented caveat).
- Severity -> strength is linear and monotone per artifact; the three
  reporting levels are mild / moderate / severe = 1/3, 2/3, 1.
- Reliability fed to the model: 1 = clean, 0 = missing (source dropped),
  corrupted = 1 - 0.9 * severity (so the worst corruption, 0.1, stays
  distinct from "missing").
"""
import numpy as np

ARTIFACTS = ("motion", "ghosting", "bias", "rician")
LEVELS = (("mild", 1.0 / 3.0), ("moderate", 2.0 / 3.0), ("severe", 1.0))

# strength at severity 1.0
RICIAN_SIGMA_MAX = 0.20     # noise sigma as a fraction of mean brain signal
BIAS_LOG_GAIN_MAX = 0.60    # peak |log gain|  -> gain in [0.55, 1.82]
GHOST_INTENSITY_MAX = 0.80  # attenuation of the selected k-space lines
GHOST_NUM_RANGE = (4, 10)   # ghosts, TorchIO default range
GHOST_RESTORE = 0.02        # fraction of centre lines restored (TorchIO)
MOTION_ROT_MAX_DEG = 8.0
MOTION_TRANS_MAX_PX = 8.0
MOTION_EVENTS_RANGE = (1, 3)  # number of movements during the "scan"
MOTION_REF_MIN = 0.20       # share of central k-space lines unmoved at s=1
MOTION_BAND = "geometric"   # unmoved band share = REF_MIN ** u ("linear":
#                             1 - (1 - REF_MIN) * u). k-space energy sits at
#                             the centre, so a log-spaced band is far less
#                             convex in image error than a linear one.
# Motion error is still super-linear in the internal severity u, unlike the
# other three artifacts (linear by construction). The nominal severity s is
# therefore warped to u so that the mean brain RMSE of the corrupted source
# grows linearly in s. Knots: u at s = 0.0, 0.1, ..., 1.0, fitted on real
# IXI slices (6 val subjects x 3 contrasts x 5 slices x 3 draws,
# scripts/calibrate_corruptions.py, 2026-12-01). None = no warp (u = s).
MOTION_WARP = (0.000, 0.210, 0.328, 0.431, 0.531, 0.623, 0.707, 0.784, 0.860, 0.930, 1.000)

MASK_MARGIN = 0.3           # same margin as data.brain_mask


def reliability_from_severity(severity):
    return 1.0 - 0.9 * float(severity)


def background_value(slice_z):
    corners = np.concatenate([
        slice_z[:8, :8].ravel(), slice_z[:8, -8:].ravel(),
        slice_z[-8:, :8].ravel(), slice_z[-8:, -8:].ravel()])
    return float(np.median(corners))


# --------------------------------------------------------------------------
# artifacts, each on a non-negative magnitude image m (H, W) float32/64
# --------------------------------------------------------------------------

def rician(m, severity, rng):
    brain = m > MASK_MARGIN
    ref = float(m[brain].mean()) if brain.any() else 1.0
    sigma = severity * RICIAN_SIGMA_MAX * ref
    n1 = rng.normal(0.0, sigma, m.shape)
    n2 = rng.normal(0.0, sigma, m.shape)
    return np.sqrt((m + n1) ** 2 + n2 ** 2)


def bias_field(shape, severity, rng, order=3):
    h, w = shape
    y = np.linspace(-1.0, 1.0, h)[:, None]
    x = np.linspace(-1.0, 1.0, w)[None, :]
    f = np.zeros(shape)
    for i in range(order + 1):
        for j in range(order + 1 - i):
            if i == 0 and j == 0:
                continue
            f += rng.uniform(-1.0, 1.0) * (y ** i) * (x ** j)
    f -= f.mean()
    f /= max(np.abs(f).max(), 1e-8)
    return np.exp(severity * BIAS_LOG_GAIN_MAX * f)


def bias(m, severity, rng):
    return m * bias_field(m.shape, severity, rng)


def ghosting(m, severity, rng):
    axis = int(rng.integers(0, 2))
    num = int(rng.integers(GHOST_NUM_RANGE[0], GHOST_NUM_RANGE[1] + 1))
    intensity = severity * GHOST_INTENSITY_MAX
    k = np.fft.fftshift(np.fft.fft2(m))
    if axis == 1:
        k = k.T
    n = k.shape[0]
    c = n // 2
    half = max(1, int(round(GHOST_RESTORE * n / 2)))
    centre = k[c - half:c + half + 1].copy()
    k[::num] *= 1.0 - intensity
    k[c - half:c + half + 1] = centre
    if axis == 1:
        k = k.T
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))


def _rigid(m, deg, ty, tx):
    """Rotate about the image centre by ``deg`` then translate by (ty, tx)
    pixels; bilinear, zero fill."""
    h, w = m.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    th = np.deg2rad(deg)
    cos, sin = np.cos(th), np.sin(th)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64),
                         np.arange(w, dtype=np.float64), indexing="ij")
    dy, dx = yy - cy - ty, xx - cx - tx
    sy = cos * dy + sin * dx + cy      # inverse rotation -> source coords
    sx = -sin * dy + cos * dx + cx
    y0, x0 = np.floor(sy).astype(np.int64), np.floor(sx).astype(np.int64)
    fy, fx = sy - y0, sx - x0
    out = np.zeros_like(m, dtype=np.float64)
    for oy, wy in ((0, 1.0 - fy), (1, fy)):
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            yi, xi = y0 + oy, x0 + ox
            ok = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
            out += np.where(ok, m[np.clip(yi, 0, h - 1),
                                  np.clip(xi, 0, w - 1)], 0.0) * wy * wx
    return out


def motion_ref_share(severity):
    """Share of central phase-encode lines that keep the reference pose."""
    if MOTION_BAND == "geometric":
        return MOTION_REF_MIN ** severity
    return 1.0 - (1.0 - MOTION_REF_MIN) * severity


def motion_internal_severity(severity):
    if MOTION_WARP is None:
        return float(severity)
    return float(np.interp(severity, np.linspace(0.0, 1.0, len(MOTION_WARP)),
                           MOTION_WARP))


def motion(m, severity, rng):
    severity = motion_internal_severity(severity)
    axis = int(rng.integers(0, 2))
    n_events = int(rng.integers(MOTION_EVENTS_RANGE[0],
                                MOTION_EVENTS_RANGE[1] + 1))
    n = m.shape[axis]
    # Phase-encode lines are acquired in order; movements happen at random
    # times, splitting the lines into n_events + 1 segments, each with its
    # own pose. A central band of k-space keeps the reference pose so the
    # anatomy stays aligned with the clean target (TorchIO de-means its
    # transforms for the same reason). Severity scales BOTH the motion
    # amplitude and the share of k-space acquired while displaced: the
    # reference band shrinks from all lines (s -> 0) to MOTION_REF_MIN of
    # them (s = 1). Amplitude alone saturates once the displaced lines
    # decorrelate, which would flatten the severity curve.
    half = int(round(motion_ref_share(severity) * n / 2))
    centre = n // 2
    lines = np.arange(n)
    moved = (lines < centre - half) | (lines > centre + half)
    cuts = np.sort(rng.choice(np.arange(1, n), size=n_events, replace=False))
    bounds = np.concatenate([[0], cuts, [n]])
    k = np.fft.fftshift(np.fft.fft2(m))
    for a, b in zip(bounds[:-1], bounds[1:]):
        deg = rng.uniform(-1.0, 1.0) * severity * MOTION_ROT_MAX_DEG
        ty = rng.uniform(-1.0, 1.0) * severity * MOTION_TRANS_MAX_PX
        tx = rng.uniform(-1.0, 1.0) * severity * MOTION_TRANS_MAX_PX
        sel = moved & (lines >= a) & (lines < b)
        if not sel.any():
            continue
        kp = np.fft.fftshift(np.fft.fft2(_rigid(m, deg, ty, tx)))
        if axis == 0:
            k[sel, :] = kp[sel, :]
        else:
            k[:, sel] = kp[:, sel]
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))


_FUNCS = {"motion": motion, "ghosting": ghosting, "bias": bias,
          "rician": rician}


def corrupt(slice_z, artifact, severity, rng):
    """Corrupt one z-scored slice (H, W). Returns float32, same space."""
    if severity <= 0:
        return slice_z.astype(np.float32)
    bg = background_value(slice_z)
    m = np.clip(slice_z.astype(np.float64) - bg, 0.0, None)
    out = _FUNCS[artifact](m, float(severity), rng)
    return (out + bg).astype(np.float32)


# --------------------------------------------------------------------------
# self-test:  python corruptions.py [--npz SUBJECT.npz] [--out grid.png]
# --------------------------------------------------------------------------

def _phantom(rng, size=256):
    """Brain-like z-scored phantom: ellipses on a constant background."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size),
                         indexing="ij")
    img = np.zeros((size, size))
    img[(xx / 0.70) ** 2 + (yy / 0.85) ** 2 < 1] = 1.0
    img[(xx / 0.60) ** 2 + (yy / 0.75) ** 2 < 1] = 0.6
    img[((xx - 0.2) / 0.15) ** 2 + (yy / 0.3) ** 2 < 1] = 0.25
    img[((xx + 0.2) / 0.15) ** 2 + (yy / 0.3) ** 2 < 1] = 0.25
    img += 0.05 * np.sin(18 * xx) * np.cos(14 * yy) * (img > 0)
    brain = img > 0
    return ((img - img[brain].mean()) / img[brain].std()).astype(np.float32)


def _selftest(npz=None, out=None):
    import time
    rng = np.random.default_rng(0)
    if npz:
        with np.load(npz) as d:
            stack = d["t2"]
            clean = stack[stack.shape[0] // 2].astype(np.float32)
        print(f"self-test on real slice from {npz}")
    else:
        clean = _phantom(rng)
        print("self-test on synthetic phantom")
    bg = background_value(clean)
    brain = clean > bg + MASK_MARGIN
    rows, ok = [], True
    for art in ARTIFACTS:
        errs, tiles = [], [clean]
        for name, sev in LEVELS:
            rm, t0 = [], time.time()
            for rep in range(8):
                c = corrupt(clean, art, sev, np.random.default_rng([1, rep]))
                assert c.shape == clean.shape and c.dtype == np.float32
                assert np.isfinite(c).all(), f"{art}: non-finite output"
                rm.append(np.sqrt(((c - clean) ** 2)[brain].mean()))
            ms = (time.time() - t0) / 8 * 1000
            errs.append(float(np.mean(rm)))
            tiles.append(corrupt(clean, art, sev, np.random.default_rng([1, 0])))
            print(f"  {art:9s} {name:9s} sev {sev:.2f}  brain RMSE "
                  f"{errs[-1]:.3f}  {ms:.1f} ms/slice")
        mono = errs[0] < errs[1] < errs[2]
        ok &= mono
        print(f"  {art:9s} severity-monotone: {'OK' if mono else 'FAIL'}")
        rows.append(np.concatenate(tiles, axis=1))
    a = corrupt(clean, "motion", 0.5, np.random.default_rng(7))
    b = corrupt(clean, "motion", 0.5, np.random.default_rng(7))
    det = bool(np.array_equal(a, b))
    same = bool(np.array_equal(corrupt(clean, "bias", 0.0, rng), clean))
    ok &= det and same
    print(f"  deterministic given rng: {'OK' if det else 'FAIL'}; "
          f"severity 0 is identity: {'OK' if same else 'FAIL'}")
    if out:
        from PIL import Image
        grid = np.concatenate(rows, axis=0)
        img = ((np.clip(grid, -3, 3) + 3) / 6 * 255).astype(np.uint8)
        Image.fromarray(img).save(out)
        print(f"  grid (rows: {', '.join(ARTIFACTS)}; cols: clean, mild, "
              f"moderate, severe) -> {out}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import argparse
    import sys
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    sys.exit(0 if _selftest(a.npz, a.out) else 1)
