# Drawing code of fig_examples.pdf (Fig. 4). It runs in the Claude Science compute session with that
# plugin's figure-style helpers; elsewhere the loader below falls back to plain matplotlib.
# Inputs: results/v2/examples/examples.json, results/v2/full_mi.json (stored LSM picks of the item) and
# examples.npz (as for Fig. 1).
# Output: paper_figures/fig_examples.pdf, copied to paper/figures/.

# Methods:
# 1. One test item (IXI055, sagittal slice 58 of 90, PD target from T1 and T2, T1 affected) chosen by a rule fixed before any image was viewed: closest to the median gain of the confidence-gated hybrid over the 2D blind network in misalign2, rician/sev and motion/sev, among central-third slices (scripts/dump_examples.py); the first of the three conditions is shown.
# 2. The seed-0 2D blind, 2D oracle (true r), a25 and hybrid networks were re-run on CPU for this item; the PSNRs printed are those stored from the reported evaluation (recomputed PSNRs differ by at most 0.02 dB).
# 3. LSM + a25: the learned matcher picks offset +2 (stored test run), as gated MI does, so a25 reads the same input and gives the same output as in the stored gated-MI image; anchor code names the unaffected T2.
# 4. Error maps: |output - target| in z-score units inside the metric mask; LOSO map: |f(x_T1,0) - f(0,x_T2)| of the blind network, same mask.
# 5. Images flipped vertically for display (superior up).
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, json, matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
apply_figure_style(sizes=(8, 7, 7))
D = np.load("paper_figures/examples/examples.npz")
M = json.load(open("paper_figures/examples/examples.json"))
LSM = json.load(open("/home/claude/cross-contrast-mri/results/v2/full_mi.json"))["test"]["example"]
for k in ("misalign2",):       # same a25 input as the stored images, same PSNR
    off = int(LSM[k]["off_good"])
    assert off == (int(M["conditions"][k]["mi_pick"]) if M["conditions"][k]["gate_reselects"] else 0)
    assert abs(LSM[k]["psnr_lsm_good"] - M["conditions"][k]["psnr_stored"]["conf"]) < 0.005
mask = np.flipud(D["mask"] > 0)
f = np.flipud
conds = [("misalign2", "misalign2", "T1 misaligned\nby 2 slices")]
cols = ["T1 input (affected)", "2D blind", "2D oracle (true $r$)", "a25", "LSM + a25", "PD target"]
outk = ["blind", "oracle", "a25", "conf"]
pk = {"blind": "blind", "oracle": "or_true", "a25": "a25_good", "conf": "conf"}
EV, LV = 0.5, 1.0
H, W = D["y"].shape
pw = 1.12; ph = pw * H / W
nrow = 2 * len(conds)
FH = nrow * ph + 0.24
fig = plt.figure(figsize=(7.16, FH))
gs = gridspec.GridSpec(nrow, 6, figure=fig, left=0.065, right=0.995, top=1 - 0.22 / FH,
                       bottom=0.005, wspace=0.03, hspace=0.03)
def show(ax, img, **kw):
    ax.imshow(img, interpolation="nearest", **kw); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
def tag(ax, s, loc="bl"):
    x, ha = (0.03, "left") if loc[1] == "l" else (0.97, "right")
    y, va = (0.03, "bottom") if loc[0] == "b" else (0.97, "top")
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, color="white", fontsize=7,
            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.55))
def cbar(ax, rect, cmap, vmax, label):
    cax = ax.inset_axes(rect)
    cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0, vmax / 2, vmax]); cb.ax.tick_params(labelsize=7, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    ax.text(rect[0] + rect[2] / 2, rect[1] + rect[3] + 0.04, label, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7)
for bi, (ck, mk, label) in enumerate(conds):
    cm = M["conditions"][mk]
    r0, r1 = 2 * bi, 2 * bi + 1
    ax = fig.add_subplot(gs[r0, 0]); show(ax, f(D[f"{ck}|src_k"]), cmap="gray", vmin=0, vmax=255)
    if bi == 0: ax.set_title(cols[0], fontsize=7, pad=3)
    ax.text(-0.06, 0.0, label, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=8)
    ax = fig.add_subplot(gs[r1, 0])
    show(ax, np.where(mask, f(D[f"{ck}|loso_map"]) / 127.5, 0), cmap="viridis", vmin=0, vmax=LV)
    lo = cm["loso_stored"]
    tag(ax, f"LOSO {lo:.3f}", "tl")
    for j, a in enumerate(outk):
        ax = fig.add_subplot(gs[r0, j + 1]); show(ax, f(D[f"{ck}|{a}"]), cmap="gray", vmin=0, vmax=255)
        if bi == 0: ax.set_title(cols[j + 1], fontsize=7, pad=3)
        tag(ax, f"{cm['psnr_stored'][pk[a]]:.2f} dB", "bl")
        ax = fig.add_subplot(gs[r1, j + 1])
        show(ax, np.where(mask, f(D[f"{ck}|err_{a}"]) / 127.5, 0), cmap="magma", vmin=0, vmax=EV)
        if a == "conf":
            off = int(LSM[mk]["off_good"])
            s = f"pick {off:+d}" if off else "pick 0: as a25"
            tag(ax, s, "tl")
    ax = fig.add_subplot(gs[r0, 5]); show(ax, f(D["y"]), cmap="gray", vmin=0, vmax=255)
    if bi == 0: ax.set_title(cols[5], fontsize=7, pad=3)
    ax = fig.add_subplot(gs[r1, 5]); ax.axis("off")
    if bi == 0:
        cbar(ax, [0.12, 0.60, 0.76, 0.09], "magma", EV, "|output $-$ target|")
        cbar(ax, [0.12, 0.12, 0.76, 0.09], "viridis", LV, "LOSO map")
fig.savefig("paper_figures/fig_examples.pdf")
fig.savefig(os.environ["CS_WORKDIR"] + "/.cache/fig_examples.png", dpi=200)
rc = render_check(fig, final_width_in=7.16, min_pt=7)
print({k: v for k, v in rc.items() if v}, FH)
plt.close(fig)
