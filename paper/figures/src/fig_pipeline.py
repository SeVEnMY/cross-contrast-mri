# Drawing code of fig_pipeline.pdf (Fig. 1), copied verbatim from the analysis notebook
# cell(s) 78 + 80 of the Claude Science compute session that produced the PDF in
# paper/figures/. It ran in that session's Python with its figure-style helpers
# (apply_figure_style, panel_letter, focal_palette, render_check), which are not
# part of this repo: the loader lines below find nothing elsewhere, and calls such
# as focal_palette then fail. Inputs: results/v2/examples/examples.json and examples.npz (examples.npz: network volume, examples_v2.tar.xz; IXI image crops, not in the repo).
# Output was written to paper_figures/fig_pipeline.pdf and copied to paper/figures/.

# ---- figure-style helper loader (run in the same kernel before cell 78, as in cell 76) ----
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

# ---- notebook cell 78 ----
# Methods:
# 1. Thumbnails are from the same test item as the qualitative figure (IXI055, sagittal slice 58, PD target, T1 misaligned by 2 slices), from the seed-0 networks re-run on CPU (scripts/dump_examples.py).
# 2. LOSO map: |f(x_T1,0) - f(0,x_T2)| of the 2D blind network inside the metric mask; LOSO score and gate thresholds as stored from the reported evaluation.
# 3. NMI: normalised mutual information (32-bin joint histogram over the T2 foreground) of each of the 7 candidate T1 slices with the T2 slice; margin = NMI(pick) - NMI(centre).
# 4. Output PSNR as reported (target foreground within the common field of view).
# 5. Images flipped vertically for display (superior up).
import numpy as np, json, os, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
apply_figure_style(sizes=(8, 7, 7))
D = np.load("paper_figures/examples/examples.npz")
M = json.load(open("paper_figures/examples/examples.json"))
C = M["conditions"]["misalign2"]
LAM, DEL = M["lam"], M["delta"]
mask = np.flipud(D["mask"] > 0)
f = np.flipud
ACC = "#1f5fa8"; GREY = "#8a8a8a"
FW, FH = 7.16, 2.35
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
                                       arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#444444"))
def title(x, s):
    txt(x, FH - 0.12, s, fontsize=8, fontweight="bold", color=ACC)
gray = dict(cmap="gray", vmin=0, vmax=255)
# (a) inputs
title(0.62, "Inputs")
w = 0.78
for d in (2, 1):   # shadow slices behind the T1 slice: a window of 7
    fig.patches.append(Rectangle(((0.24 + 0.05 * d) / FW, (1.18 + 0.05 * d) / FH), w / FW, w * asp / FH,
                                 transform=fig.transFigure, fc="#d9d9d9", ec="#777777", lw=0.5))
img_ax(0.24, 1.18, w, f(D["misalign2|src_k"]), **gray)
txt(0.62, 1.08, "T1, 7-slice window\n(acquired 2 slices off)", va="top")
img_ax(0.24, 0.12, w, f(D["src_anchor"]), **gray)
txt(0.62, 0.02 + w * asp + 0.16, "", va="top")
txt(1.10, 0.12 + w * asp / 2, "T2\n(anchor)", ha="left")
# (b) detect
arrow(1.42, 1.18 + w * asp / 2, 1.62, 1.18 + w * asp / 2)
title(2.12, "1  Detect: LOSO")
img_ax(1.66, 0.98, 0.92, np.where(mask, f(D["misalign2|loso_map"]) / 127.5, 0), cmap="viridis", vmin=0, vmax=1.0)
txt(2.12, 0.86, "$|f(x_{T1},0)-f(0,x_{T2})|$", va="top")
txt(2.12, 0.52, f"LOSO = {C['loso_stored']:.3f}\n> $\\lambda$ = {LAM:.3f}: alarm", va="top")
# (c) MI re-selection
arrow(2.62, 1.38, 2.80, 1.38)
title(3.95, "2  MI slice re-selection")
nmi = np.array(C["nmi_good"]); offs = np.arange(-3, 4); pick = int(C["mi_pick"])
tw, gap, x0 = 0.285, 0.035, 2.86
for i, o in enumerate(offs):
    fr = ACC if o == pick else ("#444444" if o == 0 else None)
    img_ax(x0 + i * (tw + gap), 1.42, tw, f(D["cands"][i]), frame=fr, **gray)
    txt(x0 + i * (tw + gap) + tw / 2, 1.33, f"{o:+d}" if o else "0", va="top",
        color=ACC if o == pick else "k")
txt(x0 - 0.04, 1.42 + tw * asp / 2, "T1\noffset", ha="right", fontsize=7)
bx = fig.add_axes([x0 / FW, 0.34 / FH, (7 * tw + 6 * gap) / FW, 0.72 / FH])
bx.bar(offs, nmi, width=0.7, color=[ACC if o == pick else ("#444444" if o == 0 else "#c8c8c8") for o in offs])
bx.set_ylim(1.0, 1.09); bx.set_xlim(-3.6, 3.6)
bx.set_xticks([]); bx.set_yticks([1.0, 1.04, 1.08]); bx.set_ylabel("NMI with T2", fontsize=7)
bx.tick_params(labelsize=7, length=2)
for s in ("top", "right"): bx.spines[s].set_visible(False)
d = nmi[pick + 3] - nmi[3]
txt(3.95, 0.12, f"margin {d:.3f} $\\geq \\delta$ = {DEL:.4f}: re-select {pick:+d}", color=ACC)
# (d) a25
arrow(5.13, 1.38, 5.33, 1.38)
title(6.24, "3  2.5D anchor network a25")
box = FancyBboxPatch((5.40 / FW, 1.22 / FH), 1.70 / FW, 0.80 / FH, boxstyle="round,pad=0.01,rounding_size=0.02",
                     transform=fig.transFigure, fc="#eef3fa", ec=ACC, lw=0.9)
fig.patches.append(box)
txt(6.25, 1.62, "NAFNet-32 input:\nT1 window re-centred on pick (7)\n+ T2 window (7) + anchor code",
    fontsize=7)
arrow(6.25, 1.20, 6.25, 1.02)
wo = 0.80
img_ax(5.42, 0.12, wo, f(D["misalign2|conf"]), **gray)
img_ax(6.30, 0.12, wo, f(D["y"]), **gray)
txt(5.82, 0.12 + wo * asp + 0.04, f"PD output, {C['psnr_stored']['conf']:.2f} dB", va="bottom")
txt(6.70, 0.12 + wo * asp + 0.04, "PD target", va="bottom")
out = "paper_figures/fig_pipeline.pdf"
fig.savefig(out, bbox_inches=None)
fig.savefig(os.environ["CS_WORKDIR"] + "/.cache/fig_pipeline.png", dpi=220, bbox_inches=None)
rc = render_check(fig, final_width_in=7.16, min_pt=7)
print({k: v for k, v in rc.items() if v})
plt.close(fig)

# ---- notebook cell 80 ----
# Methods:
# 1. Thumbnails are from the same test item as the qualitative figure (IXI055, sagittal slice 58, PD target, T1 misaligned by 2 slices), from the seed-0 networks re-run on CPU (scripts/dump_examples.py).
# 2. LOSO map: |f(x_T1,0) - f(0,x_T2)| of the 2D blind network inside the metric mask; LOSO score and gate thresholds as stored from the reported evaluation.
# 3. NMI: normalised mutual information (32-bin joint histogram over the T2 foreground) of each of the 7 candidate T1 slices with the T2 slice; margin = NMI(pick) - NMI(centre).
# 4. Output PSNR as reported (target foreground within the common field of view).
# 5. Images flipped vertically for display (superior up).
fig = plt.figure(figsize=(FW, FH))
title(0.62, "Inputs")
w = 0.78
for dd in (2, 1):
    fig.patches.append(Rectangle(((0.20 + 0.05 * dd) / FW, (1.18 + 0.05 * dd) / FH), w / FW, w * asp / FH,
                                 transform=fig.transFigure, fc="#d9d9d9", ec="#777777", lw=0.5, zorder=-5))
img_ax(0.20, 1.18, w, f(D["misalign2|src_k"]), frame="#777777", **gray)
txt(0.62, 1.08, "T1, 7-slice window\n(acquired 2 slices off)", va="top")
img_ax(0.20, 0.12, w, f(D["src_anchor"]), **gray)
txt(1.04, 0.12 + w * asp / 2, "T2\n(anchor)", ha="left")
arrow(1.36, 1.18 + w * asp / 2, 1.56, 1.18 + w * asp / 2)
title(2.06, "1  Detect: LOSO")
img_ax(1.60, 0.98, 0.92, np.where(mask, f(D["misalign2|loso_map"]) / 127.5, 0), cmap="viridis", vmin=0, vmax=1.0)
txt(2.06, 0.88, "$|f(x_{T1},0)-f(0,x_{T2})|$", va="top")
txt(2.06, 0.50, f"LOSO = {C['loso_stored']:.3f}\n> $\\lambda$ = {LAM:.3f}: alarm", va="top")
tw, gap, x0 = 0.26, 0.03, 3.05
arrow(2.56, 1.42 + tw * asp / 2, 2.98, 1.42 + tw * asp / 2)
title(4.03, "2  MI slice re-selection")
for i, o in enumerate(offs):
    fr = ACC if o == pick else ("#444444" if o == 0 else None)
    img_ax(x0 + i * (tw + gap), 1.42, tw, f(D["cands"][i]), frame=fr, **gray)
    txt(x0 + i * (tw + gap) + tw / 2, 1.36, f"{o:+d}" if o else "0", va="top",
        color=ACC if o == pick else "k")
txt(4.03, 1.20, "T1 slice offset (0 = as acquired)", va="top")
bx = fig.add_axes([x0 / FW, 0.36 / FH, (7 * tw + 6 * gap) / FW, 0.62 / FH])
bx.bar(offs, nmi - 1.0, bottom=1.0, width=0.7,
       color=[ACC if o == pick else ("#444444" if o == 0 else "#c8c8c8") for o in offs])
bx.set_ylim(1.0, 1.09); bx.set_xlim(-3.6, 3.6)
bx.set_xticks([]); bx.set_yticks([1.0, 1.04, 1.08]); bx.set_ylabel("NMI with T2", fontsize=7)
bx.tick_params(labelsize=7, length=2)
for s in ("top", "right"): bx.spines[s].set_visible(False)
txt(4.03, 0.14, f"margin {d:.3f} $\\geq \\delta$ = {DEL:.4f}: re-select {pick:+d}", color=ACC)
arrow(5.10, 1.42 + tw * asp / 2, 5.32, 1.42 + tw * asp / 2)
title(6.25, "3  2.5D anchor network a25")
fig.patches.append(FancyBboxPatch((5.40 / FW, 1.22 / FH), 1.70 / FW, 0.80 / FH,
                                  boxstyle="round,pad=0.01,rounding_size=0.02", transform=fig.transFigure,
                                  fc="#eef3fa", ec=ACC, lw=0.9))
txt(6.25, 1.62, "NAFNet-32 input:\nT1 window re-centred on pick (7)\n+ T2 window (7) + anchor code")
arrow(6.25, 1.20, 6.25, 1.02)
img_ax(5.42, 0.12, wo, f(D["misalign2|conf"]), **gray)
img_ax(6.30, 0.12, wo, f(D["y"]), **gray)
txt(5.82, 0.12 + wo * asp + 0.04, f"PD output, {C['psnr_stored']['conf']:.2f} dB", va="bottom")
txt(6.70, 0.12 + wo * asp + 0.04, "PD target", va="bottom")
fig.savefig(out, bbox_inches=None)
fig.savefig(os.environ["CS_WORKDIR"] + "/.cache/fig_pipeline.png", dpi=220, bbox_inches=None)
rc = render_check(fig, final_width_in=7.16, min_pt=7)
print({k: v for k, v in rc.items() if v})
plt.close(fig)
