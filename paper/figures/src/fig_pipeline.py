# Drawing code of fig_pipeline.pdf (Fig. 1). It runs in the Claude Science compute session with that
# plugin's figure-style helpers; elsewhere the loader below falls back to plain matplotlib.
# Inputs: results/v2/examples/examples.json, results/v2/lsm_example.json and examples.npz
# (network volume, examples_v2.tar.xz; IXI image crops, not in the repo).
# Output: paper_figures/fig_pipeline.pdf, copied to paper/figures/.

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

# Methods:
# 1. Thumbnails are from the test item of the qualitative figure (IXI055, sagittal slice 58, PD target, T1 misaligned by 2 slices); network outputs re-computed on CPU (scripts/dump_examples.py).
# 2. LSM scores of the 7 candidate T1 slices against the T2 slice (scripts/lsm_example.py), shown relative to the highest, in thousands.
# 3. NMI: normalised mutual information (32-bin joint histogram over the T2 foreground) of the same pairs.
# 4. PSNRs as reported by the test evaluation (target foreground within the common field of view).
# 5. Images flipped vertically for display (superior up).
import numpy as np, json, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
apply_figure_style(sizes=(8, 7, 7))
D = np.load("paper_figures/examples/examples.npz")
M = json.load(open("paper_figures/examples/examples.json"))
L = json.load(open("/home/claude/cross-contrast-mri/results/v2/lsm_example.json"))["misalign2"]
C = M["conditions"]["misalign2"]
pick = L["pick"]
assert pick == int(C["mi_pick"]) == -int(C["shift"])       # same window for a25: same output as stored
f = np.flipud
ACC, GREY = "#1b4f9c", "#444444"
FW, FH = 7.16, 2.4
fig = plt.figure(figsize=(FW, FH))
asp = D["y"].shape[0] / D["y"].shape[1]
def img_ax(x, y, w, img, frame=None, **kw):
    ax = fig.add_axes([x / FW, y / FH, w / FW, w * asp / FH])
    ax.imshow(img, interpolation="nearest", **kw); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame is not None); s.set_edgecolor(frame or "k"); s.set_linewidth(1.6)
    return ax
def txt(x, y, s, **kw):
    kw.setdefault("fontsize", 7); kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    fig.text(x / FW, y / FH, s, **kw)
def arrow(x0, y0, x1, y1):
    fig.patches.append(FancyArrowPatch((x0 / FW, y0 / FH), (x1 / FW, y1 / FH), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, lw=1.0, color=GREY))
def title(x, s):
    txt(x, FH - 0.11, s, fontsize=8, fontweight="bold", color=ACC)
gray = dict(cmap="gray", vmin=0, vmax=255)
# inputs
title(0.66, "Inputs")
w = 0.80
for dd in (2, 1):
    fig.patches.append(Rectangle(((0.20 + 0.05 * dd) / FW, (1.24 + 0.05 * dd) / FH), w / FW, w * asp / FH,
                                 transform=fig.transFigure, fc="#d9d9d9", ec="#777777", lw=0.5, zorder=-5))
img_ax(0.20, 1.24, w, f(D["misalign2|src_k"]), frame="#777777", **gray)
txt(0.64, 1.15, "T1, 7-slice window\n(acquired 2 slices off)", va="top")
img_ax(0.20, 0.12, w, f(D["src_anchor"]), **gray)
txt(1.05, 0.12 + w * asp / 2, "T2\n(anchor)", ha="left")
# slice matcher
tw, gap, x0 = 0.30, 0.035, 1.98
offs = np.arange(-3, 4)
cx = [x0 + i * (tw + gap) + tw / 2 for i in range(7)]
xm = (cx[0] + cx[-1]) / 2
title(xm, "1  Learned slice matcher")
arrow(1.38, 1.62 + tw * asp / 2, x0 - 0.08, 1.62 + tw * asp / 2)
for i, o in enumerate(offs):
    fr = ACC if o == pick else (GREY if o == 0 else None)
    img_ax(x0 + i * (tw + gap), 1.72, tw, f(D["cands"][i]), frame=fr, **gray)
    txt(cx[i], 1.66, f"{o:+d}" if o else "0", va="top", color=ACC if o == pick else "k")
txt(xm, 1.50, "T1 slice offset (0 = as acquired)", va="top")
def scores(y, h, v, lab, ticks):
    ax = fig.add_axes([x0 / FW, y / FH, (7 * tw + 6 * gap) / FW, h / FH])
    ax.plot(range(7), v, color="#9a9a9a", lw=1.0, zorder=1)
    ax.scatter(range(7), v, s=20, zorder=2, color=[ACC if o == pick else (GREY if o == 0 else "#b8b8b8") for o in offs])
    ax.set_xlim(-0.5, 6.5); ax.set_xticks([]); ax.set_yticks(ticks); ax.set_ylabel(lab, fontsize=7)
    ax.tick_params(labelsize=7, length=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return ax
sc = np.array(L["scores"]); sc = (sc - sc.max()) / 1000
a1 = scores(0.80, 0.46, sc, "LSM", [-5, 0]); a1.set_ylim(-6.2, 0.9)
a2 = scores(0.14, 0.46, np.array(C["nmi_good"]), "NMI", [1.02, 1.08]); a2.set_ylim(1.012, 1.088)
fig.align_ylabels([a1, a2])
# a25 and outputs
xr0, wo, go = 4.62, 0.78, 0.07
xr = xr0 + (3 * wo + 2 * go) / 2
title(xr, "2  2.5D anchor network a25")
arrow(cx[-1] + tw / 2 + 0.07, 1.62 + tw * asp / 2, xr0 - 0.05, 1.62 + tw * asp / 2)
fig.patches.append(FancyBboxPatch((xr0 / FW, 1.36 / FH), (3 * wo + 2 * go) / FW, 0.74 / FH,
                                  boxstyle="round,pad=0.01,rounding_size=0.02", transform=fig.transFigure,
                                  fc="#eef3fa", ec=ACC, lw=0.9))
txt(xr, 1.73, "NAFNet-32 input:\nT1 window re-centred on the pick (7)\n+ T2 window (7) + anchor code")
ys = 0.10
x1 = [xr0 + i * (wo + go) for i in range(3)]
arrow(x1[1] + wo / 2, 1.34, x1[1] + wo / 2, 1.14)
S = C["psnr_stored"]
for x, k, lab in ((x1[0], "misalign2|blind", f"2D blind,\n{S['blind']:.2f} dB"),
                  (x1[1], "misalign2|conf", f"LSM + a25,\n{S['conf']:.2f} dB"), (x1[2], "y", "PD target")):
    img_ax(x, ys, wo, f(D[k]), frame=ACC if "conf" in k else None, **gray)
    txt(x + wo / 2, ys + wo * asp + 0.04, lab, va="bottom", linespacing=1.0)
fig.savefig("paper_figures/fig_pipeline.pdf", bbox_inches=None)
fig.savefig(os.environ["CS_WORKDIR"] + "/.cache/fig_pipeline.png", dpi=220, bbox_inches=None)
rc = render_check(fig, final_width_in=7.16, min_pt=7)
print({k: v for k, v in rc.items() if v})
plt.close(fig)
