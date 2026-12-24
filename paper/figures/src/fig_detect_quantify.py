# Drawing code of fig_detect_quantify.pdf (Fig. 2), copied verbatim from the analysis notebook
# cell(s) 51 of the Claude Science compute session that produced the PDF in
# paper/figures/. It ran in that session's Python with its figure-style helpers
# (apply_figure_style, panel_letter, focal_palette, render_check), which are not
# part of this repo: the loader lines below find nothing elsewhere, and calls such
# as focal_palette then fail. Inputs: results/v2/v2_s0_test_tables.txt (unc_test_s0 DETECTION block, calib_all_s0 TEST block).
# Output was written to paper_figures/fig_detect_quantify.pdf and copied to paper/figures/.

# ---- notebook cell 51 ----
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
import re, numpy as np, matplotlib.pyplot as plt
from PIL import Image
T = pathlib.Path("/home/claude/cross-contrast-mri/results/v2/v2_s0_test_tables.txt").read_text()
det = T.split("DETECTION")[1].split("LOCALISATION")[0].splitlines()
auc = {}
for ln in det:
    m = re.match(r"\s+(\S+)\s+([\d.]+) \|\s+([\d.na]+)\s+([\d.na]+)\s+([\d.na]+) \|", ln)
    if m and m.group(1) != "clean":
        auc[m.group(1)] = tuple(float(m.group(i)) for i in (3, 4, 5))
cal = T.split("TEST: fit on all val clean")[1].splitlines()
cov = {}
for ln in cal:
    m = re.match(r"\s+(\S+)\s+\|\s+([\d.]+)\s+(-?[\d.]+)\s+([\d.]+) \|\s+([\d.]+)\s+(-?[\d.]+)\s+([\d.]+) \|\s+([\d.]+)\s+(-?[\d.]+)\s+([\d.]+)", ln)
    if m: cov[m.group(1)] = tuple(float(m.group(i)) for i in (2, 5, 8))
conds = ["drop","misalign1","misalign2","misalign3","rician/mod","rician/sev","motion/mod","motion/sev","ghosting/sev","bias/sev","tp/s3","tp/s5","ip0/s5"]
labs = ["Dropped source","Misalign 1 slice","Misalign 2 slices","Misalign 3 slices","Rician, moderate","Rician, severe","Motion, moderate","Motion, severe","Ghosting, severe","Bias, severe","Reg. residual, tp s3","Reg. residual, tp s5","Reg. residual, ip s5"]
apply_figure_style(sizes=(8, 7, 7))
names = ["Learned scale b", "LOSO", "Flip TTA"]
colors = {"Learned scale b": "#1b4f9c", "LOSO": "#c8731a", "Flip TTA": "#6f8f6a"}
marks = {"Learned scale b": "o", "LOSO": "s", "Flip TTA": "^"}
off = {"Learned scale b": 0.2, "LOSO": 0.0, "Flip TTA": -0.2}
fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.75), sharey=True, gridspec_kw=dict(wspace=0.12))
y = np.arange(len(conds))[::-1].astype(float)
for n, i in (("Learned scale b", 0), ("LOSO", 1), ("Flip TTA", 2)):
    axes[0].scatter([auc[c][i] for c in conds], y + off[n], marker=marks[n], s=20, color=colors[n], label=n, zorder=3)
ci = {"Learned scale b": 0, "Flip TTA": 1, "LOSO": 2}
for n in names:
    axes[1].scatter([cov[c][ci[n]] for c in conds], y + off[n], marker=marks[n], s=20, color=colors[n], zorder=3)
axes[0].axvline(0.5, color="0.6", lw=0.7, ls=":", zorder=0)
axes[1].axvline(0.90, color="0.6", lw=0.7, ls="--", zorder=0)
axes[0].set_ylim(-0.6, y.max() + 1.2)
axes[1].text(0.897, y.max() + 0.75, "nominal 0.90", fontsize=7, color="0.4", va="center", ha="right")
axes[0].set_yticks(y); axes[0].set_yticklabels(labs)
axes[0].set_xlim(0.45, 1.02); axes[1].set_xlim(0.72, 0.96)
axes[0].set_xlabel("AUROC, clean vs condition"); axes[1].set_xlabel("Coverage of nominal 90% interval")
axes[0].set_title("LOSO detects best of the three"); axes[1].set_title("TTA under-covers misaligned inputs")
panel_letter(axes[0], "a", dx=-0.62); panel_letter(axes[1], "b", dx=-0.06)
h, l = axes[0].get_legend_handles_labels()
fig.subplots_adjust(bottom=0.26)
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), handletextpad=0.3, columnspacing=1.5)
# Methods:
# 1. One blind 2D network with a Laplace scale head; three image scores from it on the test split (116 subjects): the mean learned scale b, LOSO (disagreement of its two single-source predictions) and flip TTA.
# 2. Panel a: unpaired AUROC of each score for clean items vs items of the condition (source-derived foreground mask).
# 3. Panel b: each map scaled as c*(map + delta), with c and delta fitted on clean validation pixels only; coverage = share of test target pixels whose absolute error lies inside the 90% Laplace interval.
# 4. Values read from results/v2/v2_s0_test_tables.txt (seed 0).
out = pathlib.Path("paper_figures"); out.mkdir(exist_ok=True)
fig.savefig(out / "fig_detect_quantify.pdf")
scratch = pathlib.Path(os.environ.get("CS_WORKDIR", ".")).absolute() / ".cache"; scratch.mkdir(parents=True, exist_ok=True)
fig.savefig(scratch / "figure.png")
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(scratch / "figure.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(scratch / "figure.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open(scratch / "figure.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
plt.close(fig)
