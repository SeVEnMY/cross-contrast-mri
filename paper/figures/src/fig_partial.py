# Drawing code of fig_partial.pdf (Fig. 3). It runs in the Claude Science compute session with that
# plugin's figure-style helpers; elsewhere the loader below falls back to plain matplotlib.
# Inputs: results/v2/full_mi.json (scripts/full_mi.py).
# Output: paper_figures/fig_partial.pdf, copied to paper/figures/.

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
# 1. Per-item PSNR on the test split (116 subjects, 31,149 items) from results/v2/full_mi.json; the 2.5D anchor network a25 with the right anchor in every policy.
# 2. In each series (subject, ordered contrast pair, sign) a contiguous block at a random position is displaced by 1, 2 or 3 slices; share 0 is the clean condition, 100 % the whole series.
# 3. Points are means over all items of the series, displaced or not; lines join the evaluated shares (0, 10, 25, 50, 75, 100 %).
# 4. MI per series: one offset from the NMI averaged over all slices. MI smoothed: one offset per slice from a Potts path, weights fitted on validation. MI per slice, gated: thresholds fitted on validation. LSM: learned slice matcher, no gate.
# 5. Panel d: only items whose displaced source is T1.
import json, numpy as np, matplotlib.pyplot as plt
apply_figure_style(sizes=(8, 7, 7))
D = json.load(open("/home/claude/cross-contrast-mri/results/v2/full_mi.json"))["test"]["block"]
P = [("a25", "No correction (a25)", "#8a8a8a", "s", "-"),
     ("primary", "MI per slice, gated", "#c98a5a", "^", "-"),
     ("whole", "MI per series", "#5f8f5f", "D", "--"),
     ("potts", "MI smoothed", "#a05195", "v", "-."),
     ("lsm_tb", "Learned slice matcher", "#1b4f9c", "o", "-")]
FR = (0, 10, 25, 50, 75, 100)
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1, 1, 1]))
panels = [(1, "psnr_all", "1 slice"), (2, "psnr_all", "2 slices"), (3, "psnr_all", "3 slices"),
          (1, "psnr_t1", "T1 displaced, 1 slice")]
for ax, (m, part, title), let in zip(axes, panels, "abcd"):
    for key, lab, col, mk, ls in P:
        y = [D["clean"][part][key]] + [D["m%d_f%.2f" % (m, f / 100)][part][key] for f in FR[1:]]
        ax.plot(FR, y, ls=ls, marker=mk, ms=4.2 if key == "lsm_tb" else 3.4, lw=1.5 if key == "lsm_tb" else 1.0,
                color=col, label=lab, zorder=4 if key == "lsm_tb" else 3, clip_on=False)
    ax.set_title(title); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlim(-4, 104)
    if part == "psnr_all":
        ax.set_ylim(29.2, 32.9); ax.set_yticks([30, 31, 32])
    else:
        ax.set_ylim(34.2, 35.25); ax.set_yticks([34.4, 34.6, 34.8, 35.0, 35.2])
    panel_letter(ax, let, dx=-0.2 if let != "a" else -0.26)
axes[0].set_ylabel("PSNR (dB)")
fig.subplots_adjust(left=0.065, right=0.99, top=0.87, bottom=0.31)
fig.text(0.53, 0.125, "Displaced share of the series (%)", ha="center", va="center", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.53, -0.045), handletextpad=0.4, columnspacing=1.4,
           handlelength=2.0)
fig.savefig("paper_figures/fig_partial.pdf", bbox_inches=None)
fig.savefig(os.environ["CS_WORKDIR"] + "/.cache/fig_partial.png", dpi=220, bbox_inches=None)
rc = render_check(fig, final_width_in=7.16, min_pt=7)
print({k: v for k, v in rc.items() if v})
plt.close(fig)
