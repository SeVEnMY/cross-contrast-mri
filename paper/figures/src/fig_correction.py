# Drawing code of fig_correction.pdf (Fig. 3), copied verbatim from the analysis notebook
# cell(s) 39 + 45 of the Claude Science compute session that produced the PDF in
# paper/figures/. It ran in that session's Python with its figure-style helpers
# (apply_figure_style, panel_letter, focal_palette, render_check), which are not
# part of this repo: the loader lines below find nothing elsewhere, and calls such
# as focal_palette then fail. Inputs: results/v2/diag_ctx_test.txt and results/v2/hybrid_gate2.txt (cell 39 collects them into /tmp/corr_numbers.json).
# Output was written to paper_figures/fig_correction.pdf and copied to paper/figures/.

# ---- notebook cell 39 ----
import re, pathlib, json
R = pathlib.Path("/home/claude/cross-contrast-mri/results/v2")
# 2.5D diagnostics table (test): blind, oracle_true, always_flag, gate_flag, mi_blind, aft, a2d, b25, a25
lines = (R/"diag_ctx_test.txt").read_text().splitlines()
hdr = lines[0].split()
cols = ["blind","oracle","always","gate_flag","mi_blind","aft","a2d","b25","a25","mi_acc"]
ctx = {}
for ln in lines[1:16]:
    p = ln.split()
    ctx[p[0]] = dict(zip(cols, map(float, p[1:])))
# gated MI per condition (from the gated MI block)
gmi = {}
for ln in lines:
    m = re.match(r"\s+(\S+)\s+flag ([\d.]+)\s+gatedMI ([\d.]+)", ln)
    if m: gmi[m.group(1)] = (float(m.group(2)), float(m.group(3)))
# final gate table (test) from hybrid_gate2.txt
g2 = {}
txt = (R/"hybrid_gate2.txt").read_text().split("## test: PSNR")[1].split("## test primary-a25")[0].splitlines()
for ln in txt[2:17]:
    p = ln.split()
    g2[p[0]] = dict(zip(["a25","gate_hyb","hyb","primary","safe","loso_only","marg_only","resel"], map(float, p[1:])))
name_map = {"clean":"clean","misalign1":"m1","misalign2":"m2","misalign3":"m3","rician/sev":"rician/sev","motion/sev":"motion/sev","bias/sev":"bias/sev","ghosting/sev":"ghosting/sev","rician/mod":"rician/mod","motion/mod":"motion/mod","bias/mod":"bias/mod","ghosting/mod":"ghosting/mod","misalign_f05":"f05","misalign_f15":"f15","misalign_f25":"f25"}
# consistency: a25 in both files must agree
for k, v in name_map.items():
    assert abs(ctx[k]["a25"] - g2[v]["a25"]) < 0.0015, (k, ctx[k]["a25"], g2[v]["a25"])
print(len(ctx), len(gmi), len(g2), "a25 consistent across files")
for k, v in name_map.items():
    print(f"{k:13s} blind {ctx[k]['blind']:.3f} oracle {ctx[k]['oracle']:.3f} a25 {ctx[k]['a25']:.3f} gMI {gmi[k][1]:.3f} final {g2[v]['primary']:.3f}")
json.dump({"ctx": ctx, "gmi": gmi, "g2": g2, "name_map": name_map}, open("/tmp/corr_numbers.json","w"))

# ---- notebook cell 45 ----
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
import json, numpy as np, matplotlib.pyplot as plt
from PIL import Image
apply_figure_style(sizes=(8, 7, 7))
D = json.load(open("/tmp/corr_numbers.json"))
ctx, gmi, g2, nm = D["ctx"], D["gmi"], D["g2"], D["name_map"]
names = ["2D oracle (true r)", "Gated MI re-selection", "2.5D anchor (a25)", "Hybrid + confidence gate"]
def series(conds):
    out = {n: [] for n in names}
    for c in conds:
        b = ctx[c]["blind"]
        out[names[0]].append(ctx[c]["oracle"] - b)
        out[names[1]].append(gmi[c][1] - b)
        out[names[2]].append(ctx[c]["a25"] - b)
        out[names[3]].append(g2[nm[c]]["primary"] - b)
    return out
mis = ["misalign1","misalign2","misalign3","misalign_f05","misalign_f15","misalign_f25"]
mis_lab = ["1 slice","2 slices","3 slices","0.5 slice","1.5 slices","2.5 slices"]
oth = ["clean","rician/sev","motion/sev","bias/sev","ghosting/sev","rician/mod","motion/mod","bias/mod","ghosting/mod"]
oth_lab = ["Clean","Rician, severe","Motion, severe","Bias, severe","Ghosting, severe","Rician, moderate","Motion, moderate","Bias, moderate","Ghosting, moderate"]
cols = focal_palette(names, [names[3]], "#1b4f9c", other="muted")
mk = {names[0]: ("D", False), names[1]: ("^", True), names[2]: ("s", True), names[3]: ("o", True)}
off = {names[0]: 0.24, names[1]: 0.08, names[2]: -0.08, names[3]: -0.24}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.75))
for ax, conds, labs, title in ((axes[0], mis, mis_lab, "Misaligned source"),
                               (axes[1], oth, oth_lab, "No misalignment")):
    s = series(conds)
    y = np.arange(len(conds))[::-1].astype(float)
    ax.axvline(0, color="0.6", lw=0.7, zorder=0)
    for i, n in enumerate(names):
        m, filled = mk[n]
        ax.scatter(np.array(s[n]), y + off[n], marker=m, s=26 if n == names[3] else 20,
                   facecolors=(cols[i] if filled else "white"), edgecolors=cols[i], linewidths=0.9,
                   zorder=3 if n == names[3] else 2, label=n)
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.set_title(title)
    ax.set_xlabel("PSNR gain over 2D blind network (dB)")
    ax.margins(y=0.06)
axes[0].set_xlim(-0.5, 7.2)
axes[1].set_xlim(-1.15, 0.65)
panel_letter(axes[0], "a", dx=-0.3); panel_letter(axes[1], "b", dx=-0.45)
h, l = axes[0].get_legend_handles_labels()
fig.subplots_adjust(bottom=0.3)
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.2)
# Methods:
# 1. Per-condition mean PSNR on the test split (116 subjects; every slice and target contrast) from results/v2/diag_ctx_test.txt and results/v2/hybrid_gate2.txt.
# 2. Each policy's mean PSNR minus that of the 2D blind network on the same items.
# 3. Gated MI: MI slice re-selection with the 2D blind network, applied only on a LOSO alarm (threshold fitted on validation).
# 4. Hybrid + confidence gate: re-selection fed to a25 only when LOSO and the MI margin both pass thresholds fitted on validation.
# 5. Panel a: whole-slice and fractional through-plane offsets of one source; panel b: clean inputs and image artifacts.
out = pathlib.Path("paper_figures"); out.mkdir(exist_ok=True)
fig.savefig(out / "fig_correction.pdf")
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
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(scratch / "figure.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)
