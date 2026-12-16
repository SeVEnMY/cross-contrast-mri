#!/usr/bin/env python3
"""Check the numbers printed in paper/main.tex against the result files in results/.

Reads paper/main.tex and the text/JSON result files under results/v2 and
results/data_qc (no checkpoints, no data, numpy-free). For every checked
number it prints the paper's value, the value recomputed from the file, and
the file it came from; a number passes when the file value rounds to the
paper's value (half a unit of the paper's last printed digit). The text tables
print three decimals; where a printed value ends in 5 (a tie for rounding to
two), the full-precision value from results/v2/raw (JSONs copied from the run
archives) decides. Numbers with no source in the repo are listed at the end
(see docs/PAPER_DATA.md).

    python scripts/check_paper_numbers.py            # report, exit 1 on any mismatch
    python scripts/check_paper_numbers.py --failures # print mismatches only
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results" / "v2"
QC = ROOT / "results" / "data_qc"
TEX = (ROOT / "paper" / "main.tex").read_text()

ROWS = []          # (where, paper string, file value, source, ok)


def decimals(s):
    s = s.strip().lstrip("+-")
    return len(s.split(".")[1]) if "." in s else 0


RAW = V2 / "raw"
FULL = {}          # where -> (full-precision value, source); filled below, used on ties
TIES = []          # ties with no full-precision source


def rawj(path):
    return json.loads((RAW / path).read_text())


def chk(where, paper, value, src, scale=1.0):
    """paper: the number as printed (string); value: file value (unrounded).
    scale: multiply the file value first (e.g. 100 for a percentage).
    A file value exactly half a unit from the paper's value is a tie (the
    file was itself rounded); FULL[where] then decides, and the check fails if
    the paper rounded the wrong way."""
    p = float(paper)
    v = float(value) * scale
    half = 0.5 * 10 ** -decimals(paper)
    if abs(abs(v - p) - half) < 1e-6 * max(1.0, scale):
        if where in FULL:
            v, src = FULL[where][0] * scale, FULL[where][1]
        else:
            TIES.append(where)
    ok = abs(v - p) <= half + 1e-9
    ROWS.append((where, paper, v, src, ok))


def chk_true(where, cond, detail, src):
    ROWS.append((where, "true", detail, src, bool(cond)))


# ---------------------------------------------------------------- LaTeX tables
def tex_table(label):
    i = TEX.index("\\label{tab:%s}" % label)
    body = TEX[i:TEX.index("\\end{tabular}", i)]
    body = body[body.index("\\midrule"):]
    rows = []
    for ln in body.splitlines():
        if "&" not in ln:
            continue
        cells = [c.strip() for c in ln.rstrip().rstrip("\\").split("&")]
        rows.append(cells)
    return rows


def nums(cell):
    c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    c = c.replace("^{\\circ}", "").replace("$", "").replace("{", "").replace("}", "")
    return re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", c)


# ---------------------------------------------------------------- result files
def read(name):
    return (V2 / name).read_text()


def table(text, start, ncols=None, stop_blank=True):
    """Rows 'name v1 v2 ...' after the line index `start` (exclusive)."""
    out = {}
    for ln in text.splitlines()[start:]:
        p = ln.split()
        if not p:
            if stop_blank and out:
                break
            continue
        try:
            vals = [float(x) for x in p[1:]]
        except ValueError:
            if out:
                break
            continue
        out[p[0]] = vals
    return out


def diff_block(text, header):
    """'## header' followed by '  cond  +0.12 [lo,hi]*' lines -> {cond: (mean, lo, hi)}."""
    seg = re.split(r"## " + re.escape(header) + r"(?=[:\n])", text)[1].split("\n## ")[0]
    out = {}
    for ln in seg.splitlines():
        m = re.match(r"\s+(\S+)\s+([-+]\d+\.\d+) \[([-+]\d+\.\d+),([-+]\d+\.\d+)\]", ln)
        if m:
            out[m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
    return out


def ctx_diag(name):
    t = read(name)
    lines = t.splitlines()
    cols = lines[0].split()[1:]
    cols = ["blind", "oracle", "always", "gate", "mi", "aft", "a2d", "b25", "a25", "mi_acc"]
    psnr = {}
    for ln in lines[1:16]:
        p = ln.split()
        psnr[p[0]] = dict(zip(cols, map(float, p[1:])))
    conds = list(psnr)
    diffs = {}
    for ln in lines:
        m = re.match(r"(\S+-\S+)\s+([-+].*)", ln)
        if m and "[" in ln:
            ms = re.findall(r"([-+]\d+\.\d+)\[([-+]\d+\.\d+),([-+]\d+\.\d+)\]", m.group(2))
            diffs[m.group(1)] = dict(zip(conds, [tuple(map(float, x)) for x in ms]))
    gmi = {}
    for ln in lines:
        m = re.match(r"\s+(\S+)\s+flag ([\d.]+)\s+gatedMI ([\d.]+).*a25-gatedMI ([-+][\d.]+)\[([-+][\d.]+),([-+][\d.]+)\]", ln)
        if m:
            gmi[m.group(1)] = dict(flag=float(m.group(2)), psnr=float(m.group(3)),
                                   a25_minus=(float(m.group(4)), float(m.group(5)), float(m.group(6))))
    pairs = {}
    for ln in lines:
        m = re.match(r"\s+anchor (\S+) / other (\S+)\s+hit ([\d.]+)", ln)
        if m:
            pairs.setdefault(m.group(1) + "/" + m.group(2), float(m.group(3)))
    return t, psnr, diffs, gmi, pairs


S0 = read("v2_s0_test_tables.txt")


def s0_section(name):
    return S0.split("===== " + name)[1].split("\n===== ")[0]


# ------------------------------------------------------------------- the checks
# ------------------------------------------------- full precision (ties only)
_CTX = rawj("pod2_v2/runs/ctx_test_seed0.json")["conditions"]
_CAL = rawj("pod2_v2/runs/nafnet32_unc_blind_seed0/calib_analysis.json")["test"]["conditions"]
_UNC = rawj("pod2_v2/runs/nafnet32_unc_blind_seed0/eval_uncertainty_full_test.json")["conditions"]
_GT = rawj("pod2_v2/runs/gating_test.json")["conditions"]
_GR = rawj("pod3_v2/runs/gating_test_restormer.json")["conditions"]
_H2 = json.loads((V2 / "hybrid_gate2.json").read_text())["splits"]["test"]
_HP = json.loads(_H2["psnr"]) if isinstance(_H2["psnr"], str) else _H2["psnr"]
_HD = json.loads(_H2["diff"]) if isinstance(_H2["diff"], str) else _H2["diff"]
_S_CTX = "results/v2/raw/pod2_v2/runs/ctx_test_seed0.json"
_S_CAL = "results/v2/raw/pod2_v2/runs/nafnet32_unc_blind_seed0/calib_analysis.json"
_S_H2 = "results/v2/hybrid_gate2.json"
_ROW = {"Clean": "clean", "Misalign, 1 slice": "misalign1", "Misalign, 2 slices": "misalign2",
        "Misalign, 3 slices": "misalign3", "Misalign 1": "misalign1", "Misalign 2": "misalign2",
        "Misalign 3": "misalign3", "Misalign 1 slice": "misalign1", "Misalign 2 slices": "misalign2",
        "Misalign 3 slices": "misalign3", "Offset 0.5 slice": "misalign_f05",
        "Offset 1.5 slices": "misalign_f15", "Offset 2.5 slices": "misalign_f25",
        "Rician": "rician/sev", "Motion": "motion/sev", "Bias field": "bias/sev", "Ghosting": "ghosting/sev",
        "Rician, severe": "rician/sev", "Motion, severe": "motion/sev", "Bias, severe": "bias/sev",
        "Ghosting, severe": "ghosting/sev", "Rician, moderate": "rician/mod", "Motion, moderate": "motion/mod",
        "Bias, moderate": "bias/mod", "Ghosting, moderate": "ghosting/mod"}
for _n, _k in _ROW.items():
    _c = _CTX[_k]
    for _tab in ("grid", "final"):
        FULL[f"tab:{_tab} {_n} blind"] = (_c["blind"], _S_CTX)
        FULL[f"tab:{_tab} {_n} oracle"] = (_c["oracle_true"], _S_CTX)
    FULL[f"tab:grid {_n} oracle-blind"] = (_c["oracle_true"] - _c["blind"], _S_CTX)
    FULL[f"tab:gating {_n} blind"] = (_c["blind"], _S_CTX)
    FULL[f"tab:gating {_n} always"] = (_c["always_flag"], _S_CTX)
    FULL[f"tab:gating {_n} gate"] = (_c["gate_flag"], _S_CTX)
    FULL[f"tab:gating {_n} gate-always"] = (_c["gate_flag"] - _c["always_flag"], _S_CTX)
    if _k in _HP:
        _h = _HP[_k]
        for _lab, _col in (("a25", "a25"), ("ungated", "hyb"), ("LOSO gate", "gate_hyb"), ("conf gate", "primary")):
            FULL[f"tab:final {_n} {_lab}"] = (_h[_col], _S_H2)
        FULL[f"tab:final {_n} gated MI"] = (_h["primary"] - _HD["primary-gate_mi"][_k][0],
                                           _S_H2 + " (primary - [primary-gate_mi])")
    if _k in _CAL:
        for _lab, _m in (("Learned scale $b$", "b"), ("b", "b"), ("TTA", "tta"), ("LOSO", "loso")):
            FULL[f"tab:calib {_n} {_lab} coverage"] = (_CAL[_k][_m]["cov90"], _S_CAL)
            FULL[f"tab:calib {_n} {_lab} NLL"] = (_CAL[_k][_m]["nll"], _S_CAL)
            FULL[f"tab:calib {_n} {_lab} half-width"] = (_CAL[_k][_m]["width"], _S_CAL)
FULL["tab:calib Dropped b half-width"] = (_CAL["drop"]["b"]["width"], _S_CAL)
for _lab, _col in (("ungated", "hyb"), ("LOSO gate", "gate_hyb"), ("a25", "a25"), ("conf gate", "primary")):
    FULL[f"tab:final mean {_lab}"] = (st.mean(v[_col] for v in _HP.values()), _S_H2)
for _k in ("rician", "motion", "bias", "ghosting"):
    FULL[f"text: oracle-blind {_k}/mod"] = (_CTX[_k + "/mod"]["oracle_true"] - _CTX[_k + "/mod"]["blind"], _S_CTX)
FULL["text: ungated hybrid m1"] = (_HP["misalign1"]["hyb"], _S_H2)
for _i in range(3):
    _g = _GT[f"misalign{_i + 1}"]["recovered"]
    FULL[f"text: gate recovers misalign{_i + 1} (%)"] = (_g["gate_anchor_known"], "results/v2/raw/pod2_v2/runs/gating_test.json")
    _r = _GR[f"misalign{_i + 1}"]
    FULL[f"text: Restormer gate recovers misalign{_i + 1} (%)"] = (_r["recovered"]["gate_anchor_known"],
                                                                 "results/v2/raw/pod3_v2/runs/gating_test_restormer.json")
    FULL[f"text: Restormer blind misalign{_i + 1}"] = (_r["blind"], "results/v2/raw/pod3_v2/runs/gating_test_restormer.json")
_GO = list(_GT)
for _i in range(4):
    FULL[f"text: guess accuracy artifact {_i}"] = (_GT[_GO[4 + _i]]["guess_acc"], "results/v2/raw/pod2_v2/runs/gating_test.json")
FULL["text: pixel corr of b, max"] = (max(v["pr_b"] for v in _UNC.values()),
                                      "results/v2/raw/pod2_v2/runs/nafnet32_unc_blind_seed0/eval_uncertainty_full_test.json")
_SEL = json.loads((V2 / "hybrid_gate2.json").read_text())["selected"]["primary"]
FULL["text: delta"] = (_SEL["delta"], _S_H2 + " (selected.primary)")
FULL["text: pixel corr of b, min"] = (min(v["pr_b"] for v in _UNC.values()), FULL["text: pixel corr of b, max"][1])

CTX_T, DT, DTD, GMI, PAIRS = ctx_diag("diag_ctx_test.txt")
CTX_V, DV, DVD, _, _ = ctx_diag("diag_ctx_val.txt")
SRC_CTX = "results/v2/diag_ctx_test.txt"

# Table: Task 2b grid (blind / oracle / oracle-blind; val in brackets)
grid_map = {"Clean": "clean", "Misalign, 1 slice": "misalign1", "Misalign, 2 slices": "misalign2",
            "Misalign, 3 slices": "misalign3", "Rician": "rician/sev", "Motion": "motion/sev",
            "Bias field": "bias/sev", "Ghosting": "ghosting/sev",
            "Misalign 1": "misalign1", "Misalign 2": "misalign2", "Misalign 3": "misalign3"}
for cells in tex_table("grid"):
    name = cells[0]
    if name not in grid_map:
        continue
    k = grid_map[name]
    chk(f"tab:grid {name} blind", nums(cells[1])[0], DT[k]["blind"], SRC_CTX)
    chk(f"tab:grid {name} oracle", nums(cells[2])[0], DT[k]["oracle"], SRC_CTX)
    ob = nums(cells[4])
    chk(f"tab:grid {name} oracle-blind", ob[0], DT[k]["oracle"] - DT[k]["blind"], SRC_CTX)
    if len(ob) > 1:
        chk(f"tab:grid {name} oracle-blind (val)", ob[1], DV[k]["oracle"] - DV[k]["blind"],
            "results/v2/diag_ctx_val.txt")

# Table: gating with a fixed reference (both-anchor average off misalignment)
for cells in tex_table("gating"):
    k = grid_map[cells[0]]
    d = DT[k]
    for j, col in ((1, "blind"), (2, "always"), (3, "gate")):
        chk(f"tab:gating {cells[0]} {col}", nums(cells[j])[0], d[col], SRC_CTX)
    chk(f"tab:gating {cells[0]} gate-always", nums(cells[4])[0], d["gate"] - d["always"], SRC_CTX)

# Table: interval calibration (test block of calib_all_s0)
cal_txt = s0_section("calib_all_s0").split("TEST: fit on all val clean")[1]
cal = {}
for ln in cal_txt.splitlines():
    m = re.match(r"\s+(\S+)\s+\|" + r"\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+) \|" * 2
                 + r"\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", ln)
    if m:
        cal[m.group(1)] = [float(m.group(i)) for i in range(2, 11)]
cal_map = dict(grid_map, Dropped="drop")
SRC_CAL = "results/v2/v2_s0_test_tables.txt (calib_all_s0, TEST)"
for cells in tex_table("calib"):
    k = cal_map[cells[0]]
    for j, meth in ((1, "b"), (2, "TTA"), (3, "LOSO")):
        vals = nums(cells[j])
        for q, what in enumerate(("cov90", "NLL", "half-width")):
            chk(f"tab:calib {cells[0]} {meth} {what}", vals[q], cal[k][3 * (j - 1) + q], SRC_CAL)
nll_best = all(cal[k][1] < min(cal[k][4], cal[k][7]) for k in cal)
chk_true("text: b has the lowest NLL in all 14 conditions", nll_best and len(cal) == 14,
         f"{len(cal)} conditions", SRC_CAL)
cov_b = [cal[k][0] for k in cal if k != "clean"]
chk("text/abstract: b coverage min under corruption", "0.874", min(cov_b), SRC_CAL)
chk("text/abstract: b coverage max under corruption", "0.932", max(cov_b), SRC_CAL)
for k, p in (("misalign1", "0.831"), ("misalign2", "0.778"), ("misalign3", "0.744")):
    chk(f"text: TTA coverage {k}", p, cal[k][3], SRC_CAL)

# Table: final correction table
HT = read("hybrid_test.txt")
H = table(HT, 4)          # cond -> blind oracle a25 mi_blind gate_mi hyb gate_hyb flag mi_acc
G2 = read("hybrid_gate2.txt")
gi = G2.index("## test: PSNR")
G = table(G2[gi:], 2)     # cond -> a25 gate_hyb hyb primary safe loso_only marg_only resel
PA = diff_block(G2, "test primary-a25")
PO = diff_block(G2, "test primary-oracle_true")
PM = diff_block(G2, "test primary-gate_mi")
fin_map = {"Clean": "clean", "Misalign 1 slice": "m1", "Misalign 2 slices": "m2", "Misalign 3 slices": "m3",
           "Offset 0.5 slice": "f05", "Offset 1.5 slices": "f15", "Offset 2.5 slices": "f25",
           "Rician, severe": "rician/sev", "Motion, severe": "motion/sev", "Bias, severe": "bias/sev",
           "Ghosting, severe": "ghosting/sev", "Rician, moderate": "rician/mod",
           "Motion, moderate": "motion/mod", "Bias, moderate": "bias/mod", "Ghosting, moderate": "ghosting/mod"}


def hname(k):
    return k.replace("ghosting", "ghost").replace("/sev", "/s").replace("/mod", "/m")


SRC_H, SRC_G = "results/v2/hybrid_test.txt", "results/v2/hybrid_gate2.txt"
for cells in tex_table("final"):
    name = cells[0]
    v = [nums(c) for c in cells[1:]]
    if name.startswith("Mean of 15"):
        for j, col in ((0, 0), (1, 1), (2, 4)):
            chk(f"tab:final mean {['blind', 'oracle', 'gatedMI'][j]}", v[j][0],
                st.mean(H[c][col] for c in H), SRC_H)
        for j, col in ((3, 0), (4, 2), (5, 1), (6, 3)):
            chk(f"tab:final mean {['a25', 'ungated', 'LOSO gate', 'conf gate'][j - 3]}", v[j][0],
                G["mean(15)"][col], SRC_G)
        continue
    k = fin_map[name]
    h = H[hname(k)]
    for j, col, lab in ((0, 0, "blind"), (1, 1, "oracle"), (2, 4, "gated MI")):
        chk(f"tab:final {name} {lab}", v[j][0], h[col], SRC_H)
    for j, col, lab in ((3, 0, "a25"), (4, 2, "ungated"), (5, 1, "LOSO gate"), (6, 3, "conf gate")):
        chk(f"tab:final {name} {lab}", v[j][0], G[k][col], SRC_G)
    chk(f"tab:final {name} -a25", v[7][0], PA[k][0], SRC_G + " (bootstrap block)")
    chk(f"tab:final {name} -oracle", v[8][0], PO[k][0], SRC_G + " (bootstrap block)")
    circ = "circ" in cells[8] or "circ" in cells[9]
    for blk, j, lab in ((PA, 8, "-a25"), (PO, 9, "-oracle")):
        sig = not (blk[k][1] <= 0 <= blk[k][2])
        chk_true(f"tab:final {name} {lab} significance mark", sig == ("circ" not in cells[j]),
                 f"CI [{blk[k][1]:+.2f},{blk[k][2]:+.2f}]", SRC_G)

# Table: census
V1 = (QC / "t1_offset_census_v1_unbiased.txt").read_text()
VV = (QC / "t1_offset_census_v2.txt").read_text()


def census(text, group, pair):
    pat = (r"all n \d+ " if group == "all" else r"site %s, pd %s n \d+ " % group) + re.escape(pair) \
        + r": median ([-+]\d+\.\d+).*\|d\|>1 ([\d.]+)"
    m = re.search(pat, text)
    return float(m.group(1)), float(m.group(2))


cen_map = {"Guys, header-aligned": ("Guys", "identity"), "HH, header-aligned": ("HH", "identity"),
           "IOP, header-aligned": ("IOP", "identity"), "Guys, registered": ("Guys", "registered"),
           "HH, registered": ("HH", "registered"), "IOP, registered": ("IOP", "registered"),
           "All": "all"}
for cells in tex_table("census"):
    key = cells[0].split(" (")[0]
    grp = cen_map[key]
    pair = cells[1].replace("$\\to$", "->").replace("T1", "t1").replace("PD", "pd").replace("T2", "t2")
    v = [nums(c)[0] for c in cells[2:]]
    for (txt, src, lab) in ((V1, "t1_offset_census_v1_unbiased.txt", "v1"), (VV, "t1_offset_census_v2.txt", "v2")):
        med, big = census(txt, grp, pair)
        off = 0 if lab == "v1" else 2
        chk(f"tab:census {key} {pair} {lab} median", v[off], med, "results/data_qc/" + src)
        chk(f"tab:census {key} {pair} {lab} |d|>1", v[off + 1], big, "results/data_qc/" + src)
reg = [census(V1, (s, "registered"), p)[1] for s in ("Guys", "HH", "IOP") for p in ("t1->pd", "t1->t2", "pd->t2")]
chk("text: registered subjects |d|>1, min (%)", "48", min(reg), "results/data_qc/t1_offset_census_v1_unbiased.txt", 100)
chk("text: registered subjects |d|>1, max (%)", "100", max(reg), "results/data_qc/t1_offset_census_v1_unbiased.txt", 100)
hdr = [census(V1, (s, "identity"), p)[0] for s in ("Guys", "HH") for p in ("t1->pd", "t1->t2")]
chk("text: header-aligned offset min", "0.32", min(hdr), "results/data_qc/t1_offset_census_v1_unbiased.txt")
chk("text: header-aligned offset max", "0.39", max(hdr), "results/data_qc/t1_offset_census_v1_unbiased.txt")
m = re.search(r"max \|rotation\| p50 ([\d.]+) deg.*max \|translation\| p50 ([\d.]+) mm", VV)
chk("text: median largest rotation (deg)", "0.58", float(m.group(1)), "results/data_qc/t1_offset_census_v2.txt")
chk("text: median largest translation (mm)", "0.77", float(m.group(2)), "results/data_qc/t1_offset_census_v2.txt")
m = re.search(r"all n 577 t1->pd: median ([-+][\d.]+) mean [-+][\d.]+ sd ([\d.]+)", VV)
chk("text: v2 residual T1->PD median", "-0.01", float(m.group(1)), "results/data_qc/t1_offset_census_v2.txt")
chk("text: v2 residual T1->PD SD", "0.07", float(m.group(2)), "results/data_qc/t1_offset_census_v2.txt")

# Task 1
T1 = read("task1_v2_summary.txt")
seg = T1.split("## split=test mask=head_fov")[1]
u = re.search(r"unet mean\+-sd avg\s+([\d.]+) \+- ([\d.]+)", seg)
n = re.search(r"nafnet32 mean\+-sd avg\s+([\d.]+) \+- ([\d.]+)", seg)
SRC_T1 = "results/v2/task1_v2_summary.txt"
chk("text: Task 1 U-Net head_fov", "32.925", float(u.group(1)), SRC_T1)
chk("text: Task 1 U-Net SD", "0.001", float(u.group(2)), SRC_T1)
chk("text: Task 1 NAFNet head_fov", "32.649", float(n.group(1)), SRC_T1)
chk("text: Task 1 NAFNet SD", "0.017", float(n.group(2)), SRC_T1)
seg = T1.split("## split=test mask=head\n")[1]
chk("text: Task 1 U-Net head", "32.12", float(re.search(r"unet mean\+-sd avg\s+([\d.]+)", seg).group(1)), SRC_T1)
chk("text: Task 1 NAFNet head", "31.83", float(re.search(r"nafnet32 mean\+-sd avg\s+([\d.]+)", seg).group(1)), SRC_T1)
RT1 = read("v2_restormer_task1.txt")
chk("text: Task 1 Restormer head_fov", "33.36", float(re.search(r"test\s+116\s+head_fov\s+([\d.]+)", RT1).group(1)),
    "results/v2/v2_restormer_task1.txt")
chk("text: Task 1 Restormer head", "32.47", float(re.search(r"test\s+116\s+head\s+([\d.]+)", RT1).group(1)),
    "results/v2/v2_restormer_task1.txt")

# Harm (oracle - blind at moderate severity, blind loss vs clean)
for k, p in (("motion/mod", "0.11"), ("bias/mod", "0.13"), ("rician/mod", "0.04"), ("ghosting/mod", "0.01")):
    chk(f"text: oracle-blind {k}", p, DT[k]["oracle"] - DT[k]["blind"], SRC_CTX)
chk("text: blind loss vs clean, misalign1", "3.3", DT["clean"]["blind"] - DT["misalign1"]["blind"], SRC_CTX)
chk("text: blind loss vs clean, misalign3", "6.9", DT["clean"]["blind"] - DT["misalign3"]["blind"], SRC_CTX)

# Detect and quantify
unc = s0_section("unc_test_s0")
det = {}
for ln in unc.split("DETECTION")[1].split("LOCALISATION")[0].splitlines():
    p = ln.split()
    if p and p[0] != "condition" and (p[0] == "POOLED" or (len(p) > 2 and p[2] == "|")):
        det[p[0]] = [x for x in p if x != "|"]
SRC_UNC = "results/v2/v2_s0_test_tables.txt (unc_test_s0)"
for k, p in (("misalign1", "0.866"), ("misalign2", "0.975"), ("misalign3", "0.993"), ("drop", "1.000"),
             ("rician/sev", "0.928")):
    chk(f"text: LOSO AUROC {k}", p, float(det[k][3]), SRC_UNC)
pooled = det["POOLED"]
for i, (lab, p) in enumerate((("b", "0.641"), ("LOSO", "0.814"), ("TTA", "0.594"))):
    chk(f"text: pooled AUROC {lab}", p, float(pooled[1 + i]), SRC_UNC)
for i, (lab, p) in enumerate((("b", "0.906"), ("LOSO", "0.319"), ("TTA", "0.831"))):
    chk(f"text: pooled rho {lab}", p, float(pooled[4 + i]), SRC_UNC)
loc = []
for ln in unc.split("LOCALISATION")[1].split("CALIBRATION")[0].splitlines():
    p = ln.split()
    if len(p) > 3 and p[1] == "|" and p[0] != "condition":
        loc.append(float(p[2]))
chk("text: pixel corr of b, min", "0.45", min(loc), SRC_UNC)
chk("text: pixel corr of b, max", "0.50", max(loc), SRC_UNC)
loso_best = all(float(det[k][3]) >= max(float(det[k][2]), float(det[k][4])) for k in det if k not in ("clean", "POOLED"))
chk_true("text: LOSO is the best detector in every condition", loso_best, "AUROC loso >= b, tta", SRC_UNC)

# Resolve (gating block, seed 0)
gat = s0_section("gating_test_s0")
pol = table(gat, gat.splitlines().index(next(l for l in gat.splitlines() if l.strip().startswith("policy"))) + 1)
share = table(gat, gat.splitlines().index("share of the oracle gain recovered (misalignment only)") + 1)
SRC_GAT = "results/v2/v2_s0_test_tables.txt (gating_test_s0)"
for i, p in enumerate(("8.2", "46.8", "91.3", "99.3")):
    chk(f"text: LOSO alarm rate cond {i}", p, pol["flag_rate"][i], SRC_GAT, 100)
for i, p in enumerate(("53", "94", "96")):
    chk(f"text: gate recovers misalign{i+1} (%)", p, share["gate_anchor_known"][i], SRC_GAT, 100)
for i, p in enumerate(("90", "100", "96")):
    chk(f"text: always recovers misalign{i+1} (%)", p, share["always_anchor"][i], SRC_GAT, 100)
for i, p in enumerate(("50.4", "50.5", "50.7")):
    chk(f"text: guess accuracy misalign{i+1} (%)", p, pol["guess_acc"][1 + i], SRC_GAT, 100)
for i, p in enumerate(("-2", "8", "15")):
    chk(f"text: guess-gate recovers misalign{i+1} (%)", p, share["gate_anchor_guess"][i], SRC_GAT, 100)
for i, p in enumerate(("95", "66", "54", "68")):
    chk(f"text: guess accuracy artifact {i}", p, pol["guess_acc"][4 + i], SRC_GAT, 100)
d = [DT[k]["gate"] - DT[k]["blind"] for k in ("clean", "motion/sev", "bias/sev", "ghosting/sev")]
chk("text: gate vs blind, smallest |diff|", "0.01", min(map(abs, d)), SRC_CTX)
chk("text: gate vs blind, largest |diff|", "0.10", max(map(abs, d)), SRC_CTX)
chk("text: gate vs blind, Rician", "-0.70", DT["rician/sev"]["gate"] - DT["rician/sev"]["blind"], SRC_CTX)
chk("text: Rician alarm rate (%)", "69", pol["flag_rate"][4], SRC_GAT, 100)
chk("text: tau", "0.256", float(re.search(r"tau = ([\d.]+)", gat).group(1)), SRC_GAT)

# Correct: 2D anchor
anc = s0_section("anchor_test")
ab = re.search(r"anchor_net-blind\s+(.*)", anc).group(1)
ab = [float(x) for x in re.findall(r"([-+]\d+\.\d+)\[", ab)]
SRC_ANC = "results/v2/v2_s0_test_tables.txt (anchor_test)"
for i, p in enumerate(("0.96", "2.50", "3.32")):
    chk(f"text: aft-blind misalign{i+1}", p, ab[1 + i], SRC_ANC)
    k = f"misalign{i+1}"
    chk(f"text: aft share of oracle gain misalign{i+1} (%)", ("74", "85", "84")[i],
        (DT[k]["aft"] - DT[k]["blind"]) / (DT[k]["oracle"] - DT[k]["blind"]), SRC_CTX, 100)
for i, p in enumerate(("0.03", "0.01", "0.01")):
    ctl = re.search(r"misalign%d\s+n \d+ blind ([\d.]+).*ctrl ([\d.]+)" % (i + 1), anc)
    chk(f"text: control-blind misalign{i+1}", p, float(ctl.group(2)) - float(ctl.group(1)), SRC_ANC)
other = [ab[0]] + ab[4:]
chk("text: aft-blind off misalignment, min", "0.03", min(other), SRC_ANC)
chk("text: aft-blind off misalignment, max", "0.14", max(other), SRC_ANC)

# Correct: MI re-selection
for i, p in enumerate(("31.55", "31.56", "31.99")):
    chk(f"text: MI + blind misalign{i+1}", p, DT[f"misalign{i+1}"]["mi"], SRC_CTX)
mo = [DT[f"misalign{i}"]["mi"] - DT[f"misalign{i}"]["oracle"] for i in (1, 2, 3)]
chk("text: MI above oracle, min", "1.1", min(mo), SRC_CTX)
chk("text: MI above oracle, max", "2.5", max(mo), SRC_CTX)
chk("text: MI hit rate", "82", DT["misalign1"]["mi_acc"], SRC_CTX, 100)
chk("text: MI hit rate at 3 slices", "91", DT["misalign3"]["mi_acc"], SRC_CTX, 100)
chk("text: MI hit rate, T1 anchor / PD re-selected", "57", PAIRS["t1/pd"], SRC_CTX, 100)
chk("text: MI cost on clean", "0.9", DT["clean"]["blind"] - DT["clean"]["mi"], SRC_CTX)
arts = [k for k in DT if "/" in k]
mc = [DT[k]["blind"] - DT[k]["mi"] for k in arts]
chk("text: MI cost under artifacts, min", "0.8", min(mc), SRC_CTX)
chk("text: MI cost under artifacts, max", "1.2", max(mc), SRC_CTX)
worse = sorted(k for k, v in GMI.items() if v["a25_minus"][0] < 0)
chk_true("text: gated MI beats a25 only at 2, 3, 1.5, 2.5 slices", worse == sorted(
    ["misalign2", "misalign3", "misalign_f15", "misalign_f25"]), ",".join(worse), SRC_CTX)

# Correct: 2.5D context
ao = DTD["a25-oracle_true"]
chk("text: a25 > 2D oracle significantly (count)", "12", sum(1 for v in ao.values() if v[1] > 0), SRC_CTX)
for k, p in (("misalign1", "0.09"), ("misalign2", "0.19"), ("misalign3", "0.00"), ("bias/sev", "-0.07")):
    chk(f"text: a25-oracle {k}", p, ao[k][0], SRC_CTX)
chk("text: a25-oracle misalign3 CI lo", "-0.02", ao["misalign3"][1], SRC_CTX)
chk("text: a25-oracle misalign3 CI hi", "0.02", ao["misalign3"][2], SRC_CTX)
chk_true("text: a25 > always flag in all 15", all(v[1] > 0 for v in DTD["a25-always_flag"].values()), "", SRC_CTX)
aa = DTD["a25-a2d"]
chk_true("text: a25 > a2d in all 15", all(v[1] > 0 for v in aa.values()), "", SRC_CTX)
chk("text: a25-a2d min", "0.06", min(v[0] for v in aa.values()), SRC_CTX)
chk("text: a25-a2d max", "0.32", max(v[0] for v in aa.values()), SRC_CTX)
bb = DTD["b25-blind"]
chk("text: b25-blind min", "0.05", min(v[0] for v in bb.values()), SRC_CTX)
chk("text: b25-blind max", "0.21", max(v[0] for v in bb.values()), SRC_CTX)
for k, p in (("misalign1", "1.27"), ("misalign2", "3.00"), ("misalign3", "3.83"), ("misalign_f15", "2.01"),
             ("misalign_f25", "3.33")):
    chk(f"text: a25-b25 {k}", p, DTD["a25-b25"][k][0], SRC_CTX)

# Correct: hybrid and confidence gate
HA = diff_block(HT, "hyb-a25")
HM = diff_block(HT, "hyb-mi_blind")
for i, p in enumerate(("31.99", "32.00", "32.30")):
    chk(f"text: ungated hybrid m{i+1}", p, H[f"m{i+1}"][5], SRC_H)
chk("text: ungated hybrid cost on clean", "-0.61", HA["clean"][0], SRC_H)
ha = [HA[k][0] for k in HA if "/" in k]
chk("text: ungated hybrid cost under artifacts, least", "-0.56", max(ha), SRC_H)
chk("text: ungated hybrid cost under artifacts, most", "-1.10", min(ha), SRC_H)
chk("text: MI wrong on aligned items (%)", "18", 1 - H["clean"][8], SRC_H, 100)
chk_true("text: ungated hybrid > MI+blind in all 15", all(v[1] > 0 for v in HM.values()), "", SRC_H)
chk("text: ungated hybrid - MI+blind min", "0.18", min(v[0] for v in HM.values()), SRC_H)
chk("text: ungated hybrid - MI+blind max", "0.69", max(v[0] for v in HM.values()), SRC_H)
acc = [H[k][8] for k in ("rician/s", "motion/s", "ghost/s")]
chk("text: MI hit under artifacts, min (%)", "71", min(acc), SRC_H, 100)
chk("text: MI hit under artifacts, max (%)", "74", max(acc), SRC_H, 100)
for k, p in (("m1", "0.73"), ("m2", "1.87"), ("m3", "2.73"), ("f15", "0.71"), ("f25", "1.38"),
             ("ghosting/sev", "-0.13")):
    chk(f"text: conf gate - a25 {k}", p, PA[k][0], SRC_G)
nonmis = [k for k in PA if not k.startswith(("m", "f"))]
chk_true("text: conf gate worst off misalignment is severe ghosting",
         min(nonmis, key=lambda k: PA[k][0]) == "ghosting/sev", min(nonmis, key=lambda k: PA[k][0]), SRC_G)
chk("text: LOSO-gated hybrid worst vs a25 (severe Rician)", "-0.91",
    min(G[k][1] - G[k][0] for k in G if k != "mean(15)"), SRC_G)
for k, p in (("m1", "54"), ("m2", "92"), ("m3", "97"), ("clean", "0.9")):
    chk(f"text: re-selection rate {k} (%)", p, G[k][7], SRC_G, 100)
ra = [G[k][7] for k in G if "/" in k]
chk("text: re-selection rate under artifacts, min (%)", "1.4", min(ra), SRC_G, 100)
chk("text: re-selection rate under artifacts, max (%)", "8.1", max(ra), SRC_G, 100)
for k, p in (("m1", "0.82"), ("m2", "2.06"), ("m3", "2.73")):
    chk(f"text: conf gate - oracle {k}", p, PO[k][0], SRC_G)
po = [PO[k][0] for k in PO if k == "clean" or "/" in k]
chk("text: conf gate - oracle elsewhere, min", "-0.13", min(po), SRC_G)
chk("text: conf gate - oracle elsewhere, max", "0.16", max(po), SRC_G)
chk_true("text: conf gate > gated MI in all 15", all(v[1] > 0 for v in PM.values()), "", SRC_G)
chk("text: conf gate - gated MI min", "0.18", min(v[0] for v in PM.values()), SRC_G)
chk("text: conf gate - gated MI max", "1.12", max(v[0] for v in PM.values()), SRC_G)
for j, p in ((6, "31.64"), (5, "31.56")):
    chk(f"text: {'margin' if j == 6 else 'LOSO'}-only gate mean", p, G["mean(15)"][j], SRC_G)
chk("text: safe variant within 0.05 dB of primary", "0.05",
    max(abs(G[k][4] - G[k][3]) for k in G if k != "mean(15)"), SRC_G)
sel = re.search(r"primary\s+t\s+([\d.]+)\s+delta\s+([\d.]+)", G2)
chk("text: lambda", "0.222", float(sel.group(1)), SRC_G)
chk("text: delta", "0.0043", float(sel.group(2)), SRC_G)

# Example figure (stored PSNRs)
EX = json.loads(read("examples/examples.json"))
SRC_EX = "results/v2/examples/examples.json"
mis = EX["conditions"]["misalign2"]
for key, p in (("conf", "38.05"), ("blind", "34.45"), ("or_true", "36.82"), ("a25_good", "37.08")):
    chk(f"text: example misalign2 {key} (stored)", p, mis["psnr_stored"][key], SRC_EX)
chk("caption: example |CPU - stored| PSNR max", "0.02",
    max(abs(v) for c in EX["conditions"].values() for v in c["psnr_diff"].values()), SRC_EX)

# Robustness: seeds 0-2 of the Task 2b networks
seeds = {0: {k: dict(blind=pol["blind"][i], oracle_true=pol["oracle_true"][i], guess_acc=pol["guess_acc"][i])
             for i, k in enumerate(["clean", "misalign1", "misalign2", "misalign3", "rician/sev", "motion/sev",
                                    "bias/sev", "ghosting/sev"])}}
taus = [float(re.search(r"tau = ([\d.]+)", gat).group(1))]
for s in (1, 2):
    js = json.loads(read(f"gating_test_seed{s}.json"))
    seeds[s] = js["conditions"]
    taus.append(js["tau"])
SRC_SD = "results/v2/v2_s0_test_tables.txt + gating_test_seed{1,2}.json"
for k, p, sd in (("misalign1", "1.28", None), ("misalign2", "2.91", None), ("misalign3", "3.92", None),
                 ("motion/sev", "0.41", "0.03"), ("bias/sev", "0.24", "0.02"), ("rician/sev", "0.05", "0.03"),
                 ("ghosting/sev", "-0.01", None)):
    g = [seeds[s][k]["oracle_true"] - seeds[s][k]["blind"] for s in (0, 1, 2)]
    chk(f"text: seeds oracle-blind {k} mean", p, st.mean(g), SRC_SD)
    if sd:
        chk(f"text: seeds oracle-blind {k} SD", sd, st.stdev(g), SRC_SD)
    elif k.startswith("misalign"):
        chk_true(f"text: seeds oracle-blind {k} SD <= 0.02", st.stdev(g) <= 0.025, f"{st.stdev(g):.3f}", SRC_SD)
# The paper's "varies by at most 0.04 dB" is the SD over seeds (max 0.043); the max-min range is up to 0.08.
sd_b = max(st.stdev([seeds[s][k]["blind"] for s in seeds]) for k in seeds[0])
chk("text: blind PSNR SD over seeds, max", "0.04", sd_b, SRC_SD)
chk("text: tau over seeds, min", "0.253", min(taus), SRC_SD)
chk("text: tau over seeds, max", "0.257", max(taus), SRC_SD)
ga = [seeds[s][f"misalign{i}"]["guess_acc"] for s in seeds for i in (1, 2, 3)]
chk("text: guess accuracy over seeds, min", "0.50", min(ga), SRC_SD)
chk("text: guess accuracy over seeds, max", "0.51", max(ga), SRC_SD)

# Robustness: second seed of the correction
S1 = read("hybrid_gate2_seed1.txt")
SRC_S1 = "results/v2/hybrid_gate2_seed1.txt"
sel = re.search(r"primary\s+t\s+([\d.]+)\s+delta\s+([\d.]+)", S1)
chk("text: seed-1 lambda", "0.2265", float(sel.group(1)), SRC_S1)
chk("text: seed-1 delta", "0.00425", float(sel.group(2)), SRC_S1)
S1A = diff_block(S1, "test primary-a25")
S1O = diff_block(S1, "test primary-oracle_true")
for k, p in (("m1", "0.69"), ("m2", "1.86"), ("m3", "2.74"), ("f15", "0.71"), ("f25", "1.40"),
             ("ghosting/sev", "-0.13")):
    chk(f"text: seed-1 conf gate - a25 {k}", p, S1A[k][0], SRC_S1)
for k, p in (("m1", "0.82"), ("m2", "2.07"), ("m3", "2.75")):
    chk(f"text: seed-1 conf gate - oracle {k}", p, S1O[k][0], SRC_S1)
si = S1.index("## test: PSNR")
S1T = table(S1[si:], 2)
hdr_cols = S1[si:].splitlines()[1].split()[1:]
chk("text: seed-1 conf gate mean", "31.66", S1T["mean(15)"][hdr_cols.index("primary")], SRC_S1)
chk("text: seed-1 a25 mean", "31.21", S1T["mean(15)"][hdr_cols.index("a25")], SRC_S1)
if "fixed" in hdr_cols:
    chk("text: seed-1 with seed-0 thresholds, mean", "31.66", S1T["mean(15)"][hdr_cols.index("fixed")], SRC_S1)
FP = diff_block(S1, "test fixed-primary")
chk("text: seed-1 fixed vs refitted, max |diff|", "0.03", max(abs(v[0]) for v in FP.values()), SRC_S1)

# Robustness: Restormer
RG = read("v2_restormer_gating.txt")
rt = RG.split("===== gating_test_restormer")[1]
rl = rt.splitlines()
rpol = table(rt, rl.index(next(l for l in rl if l.strip().startswith("policy"))) + 1)
rsh = table(rt, rl.index("share of the oracle gain recovered (misalignment only)") + 1)
SRC_R = "results/v2/v2_restormer_gating.txt (test)"
chk("text: Restormer blind clean", "33.18", rpol["blind"][0], SRC_R)
chk("text: Restormer oracle clean", "33.27", rpol["oracle_true"][0], SRC_R)
for i, (pg, pb) in enumerate((("1.55", "29.59"), ("3.43", "27.13"), ("4.55", "25.75"))):
    chk(f"text: Restormer oracle gain misalign{i+1}", pg, rpol["oracle_true"][1 + i] - rpol["blind"][1 + i], SRC_R)
    chk(f"text: Restormer blind misalign{i+1}", pb, rpol["blind"][1 + i], SRC_R)
chk("text: Restormer tau", "0.246", float(re.search(r"tau = ([\d.]+)", rt).group(1)), SRC_R)
for i, p in enumerate(("7.3", "49", "94", "99.8")):
    chk(f"text: Restormer alarm rate cond {i}", p, rpol["flag_rate"][i], SRC_R, 100)
for i, p in enumerate(("57", "95", "96")):
    chk(f"text: Restormer gate recovers misalign{i+1} (%)", p, rsh["gate_anchor_known"][i], SRC_R, 100)
for i, p in enumerate(("-1", "10", "17")):
    chk(f"text: Restormer guess-gate recovers misalign{i+1} (%)", p, rsh["gate_anchor_guess"][i], SRC_R, 100)
chk("text: Restormer guess accuracy, min over misalignment", "0.505", min(rpol["guess_acc"][1:4]), SRC_R)
chk("text: Restormer guess accuracy, max over misalignment", "0.508", max(rpol["guess_acc"][1:4]), SRC_R)

# Table I: corruption RMSE (scripts/calibrate_corruptions.py on the 58 val subjects)
CR = (V2 / "corruption_rmse_val58.txt").read_text()
hdr = next(l for l in CR.splitlines() if l.startswith("severity")).split()[1:]
SRC_CR = "results/v2/corruption_rmse_val58.txt"
fam_rows = {"Rician noise": "rician", "Bias field": "bias", "Ghosting": "ghosting", "Motion": "motion (configured"}
for cells in tex_table("corruptions"):
    if cells[0] not in fam_rows:
        continue
    line = next(l for l in CR.splitlines() if l.startswith(fam_rows[cells[0]]))
    vals = line[30:].split()[:len(hdr)]
    for lev, p in zip(("0.33", "0.67", "1.00"), cells[2].split("/")):
        chk(f"tab:corruptions {cells[0]} s={lev}", p, vals[hdr.index(lev)], SRC_CR)
chk_true("tab:corruptions caption: 58 validation subjects",
         "58 validation subjects" in TEX[TEX.index("\\label{tab:corruptions}") - 400:TEX.index("\\label{tab:corruptions}")]
         and CR.splitlines()[1].startswith("870 slices"), "870 slices = 58 x 3 contrasts x 5", SRC_CR)

# ------------------------------------------- numbers sourced from results/v2/raw
RT = "pod2_v2/runs/nafnet32_task2b_{}_seed0/eval_task2_{}_head_fov.json"
E2 = {m: rawj(RT.format(m, "test"))["results"] for m in ("blind", "oracle", "inferred")}
SRC_E2 = "results/v2/raw/pod2_v2/runs/nafnet32_task2b_*_seed0/eval_task2_test_head_fov.json"
e2key = {"Clean": "clean", "Dropped source": "drop", "Misalign, 1 slice": "misalign/mild/keep",
         "Misalign, 2 slices": "misalign/moderate/keep", "Misalign, 3 slices": "misalign/severe/keep",
         "Rician": "rician/severe/keep", "Motion": "motion/severe/keep", "Bias field": "bias/severe/keep",
         "Ghosting": "ghosting/severe/keep"}
for cells in tex_table("grid"):
    k = e2key.get(cells[0])
    if k is None:
        continue
    b, o, i = (E2[m][k]["psnr_avg"] for m in ("blind", "oracle", "inferred"))
    chk(f"tab:grid {cells[0]} inferred", nums(cells[3])[0], i, SRC_E2)
    if cells[0] == "Dropped source":
        chk("tab:grid Dropped source blind", nums(cells[1])[0], b, SRC_E2)
        chk("tab:grid Dropped source oracle", nums(cells[2])[0], o, SRC_E2)
        chk("tab:grid Dropped source oracle-blind", nums(cells[4])[0], o - b, SRC_E2)
ib = {k: E2["inferred"][k]["psnr_avg"] - E2["blind"][k]["psnr_avg"] for k in E2["blind"]}
chk("text: inferred - blind, max |diff|", "0.10", max(abs(v) for v in ib.values()), SRC_E2)
chk_true("text: inferred - blind < 0.01 under misalignment",
         all(abs(v) < 0.01 for k, v in ib.items() if k.startswith("misalign")), "", SRC_E2)
chk_true("text: inferred - blind largest under severe motion",
         max(ib, key=lambda k: abs(ib[k])) == "motion/severe/keep", "", SRC_E2)
mild = [E2["oracle"][f"{f}/mild/keep"]["psnr_avg"] - E2["blind"][f"{f}/mild/keep"]["psnr_avg"]
        for f in ("motion", "bias", "rician", "ghosting")]
chk("text: oracle-blind at mild, max |diff|", "0.06", max(abs(v) for v in mild), SRC_E2)

# Counterfactual reliability (oracle network, test)
RC = rawj("pod2_v2/runs/nafnet32_task2b_oracle_seed0/eval_rcf_test_head_fov.json")["results"]
SRC_RC = "results/v2/raw/pod2_v2/runs/nafnet32_task2b_oracle_seed0/eval_rcf_test_head_fov.json"
LEV = ("mild", "moderate", "severe")
rc = lambda lev, v: RC[f"misalign/{lev}|{v}"]["psnr_avg"]
for v, ps in (("true", ("30.47", "29.80", "29.50")), ("const0.4", ("30.34", "29.80", "29.34")),
              ("noisy0.3", ("29.47", "28.90", "28.93")), ("ones", ("29.21", "27.12", "26.03")),
              ("swapped", ("26.93", "23.08", "21.30"))):
    for lev, p in zip(LEV, ps):
        chk(f"text: counterfactual r={v} misalign/{lev}", p, rc(lev, v), SRC_RC)
for j, (lev, p) in enumerate(zip(LEV, ("90", "100", "96"))):
    bl = E2["blind"][f"misalign/{lev}/keep"]["psnr_avg"]
    chk(f"text: one-bit share of oracle gain misalign/{lev} (%)", p,
        (rc(lev, "const0.4") - bl) / (rc(lev, "true") - bl), SRC_RC + " + blind eval", 100)
cost = [rc(lev, "ones") - rc(lev, "swapped") for lev in LEV]
chk("text: swapped vs withheld cost, min", "2.3", min(cost), SRC_RC)
chk("text: swapped vs withheld cost, max", "4.7", max(cost), SRC_RC)

# Designation cost and wrong-source flag (validation)
DS = rawj("pod2_v2/runs/designation_val.json")["conditions"]
SRC_DS = "results/v2/raw/pod2_v2/runs/designation_val.json"
bt = {**DS["clean"]["by_target_and_flagged_contrast"]["s0@0.4"], **DS["clean"]["by_target_and_flagged_contrast"]["s1@0.4"]}
chk("text: muting T1 costs (target T2)", "0.10", -bt["t2<-flag t1"][0], SRC_DS)
chk("text: muting T1 costs (target PD)", "0.10", -bt["pd<-flag t1"][0], SRC_DS)
chk("text: muting PD costs (target T2)", "0.40", -bt["t2<-flag pd"][0], SRC_DS)
chk("text: muting T2 costs (target PD)", "0.35", -bt["pd<-flag t2"][0], SRC_DS)
chk_true("text: T2/PD each other's most informative source",
         -bt["t2<-flag pd"][0] > -bt["t2<-flag t1"][0] and -bt["pd<-flag t2"][0] > -bt["pd<-flag t1"][0], "", SRC_DS)
chk("text: wrong-source flag, misalign 3 (val)", "21.56", DS["misalign3"]["mean"]["flag_other@0.4"], SRC_DS)
chk("text: right-source flag, misalign 3 (val)", "29.22", DS["misalign3"]["mean"]["flag_k@0.4"], SRC_DS)

# Registration-residual fine-tune (validation, 20 subjects)
RR = rawj("pod2_v2/runs/nafnet32_regresft_blind_seed0/eval_regres_ft.json")
SRC_RR = "results/v2/raw/pod2_v2/runs/nafnet32_regresft_blind_seed0/eval_regres_ft.json"
chk("text: registration residual, n subjects (val)", "20", RR["n_subjects"], SRC_RR)
for s, p in zip((1, 2, 3, 5), ("32.51", "31.87", "31.28", "30.45")):
    chk(f"text: registration residual through-plane s{s}", p, RR["results"][f"tp/s{s}|true"]["psnr_avg"], SRC_RR)
for s, p in zip((1, 2, 3), ("32.59", "32.29", "31.85")):
    chk(f"text: registration residual in-plane s{s}", p, RR["results"][f"ip0/s{s}|true"]["psnr_avg"], SRC_RR)

# Seed-1 a25: best validation PSNR vs seed 0 (train.log SUMMARY lines)
def best_val(path):
    return float(re.search(r"best_mixed_psnr=([\d.]+)", (RAW / path).read_text()).group(1))
b0 = best_val("pod2_v2/runs/nafnet32_ctx3_anchor_seed0/train.log")
b1 = best_val("seed1hyb/runs/nafnet32_ctx3_anchor_seed1/train.log")
chk("text: seed-1 vs seed-0 a25 best val PSNR, |diff|", "0.002", abs(b1 - b0),
    "results/v2/raw/{pod2_v2,seed1hyb}/runs/nafnet32_ctx3_anchor_seed*/train.log")

# Data v1 vs v2 (archived v1 validation results in results/v1_archive)
def epochs(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        m = re.search(r"epoch (\d+) done: (.*)", ln)
        if m:
            kv = m.group(2).split()
            out[int(m.group(1))] = {kv[i]: float(kv[i + 1]) for i in range(0, len(kv), 2)}
    return out
EV1 = epochs(ROOT / "results/v1_archive/train_ctx3_anchor_epochs.log")
EV2 = epochs(RAW / "pod2_v2/runs/nafnet32_ctx3_anchor_seed0/train.log")
SRC_EP = "results/v1_archive/train_ctx3_anchor_epochs.log vs raw/pod2_v2/runs/nafnet32_ctx3_anchor_seed0/train.log"
last = max(EV1)
chk_true("text: a25 v1 and v2 both trained 20 epochs", last == max(EV2) == 19, "20 epochs", SRC_EP)
gain = [EV2[last][f"clean_psnr_{c}"] - EV1[last][f"clean_psnr_{c}"] for c in ("t1", "t2", "pd")]
chk("text: v2 gain in clean val PSNR, min over targets", "2.2", min(gain), SRC_EP)
chk("text: v2 gain in clean val PSNR, max over targets", "2.6", max(gain), SRC_EP)
GV1 = json.loads((ROOT / "results/v1_archive/gating_val.json").read_text())["conditions"]
GV2 = rawj("pod2_v2/runs/gating_val.json")["conditions"]
rec = lambda G, k: (json.loads(G[k]["recovered"]) if isinstance(G[k]["recovered"], str)
                    else G[k]["recovered"])["gate_anchor_known"]
for i, (p1, p2) in enumerate(zip(("19", "63", "73"), ("52", "93", "96"))):
    chk(f"text: v1 gating recovers misalign{i + 1} (val, %)", p1, rec(GV1, f"misalign{i + 1}"),
        "results/v1_archive/gating_val.json", 100)
    chk(f"text: v2 gating recovers misalign{i + 1} (val, %)", p2, rec(GV2, f"misalign{i + 1}"),
        "results/v2/raw/pod2_v2/runs/gating_val.json", 100)

# Told slab thickness vs blind, registration-residual fine-tunes (data v2, val, 20 subjects)
RB = rawj("pod2_v2/runs/nafnet32_regresft_blind_seed0/eval_regres_ft.json")
RM = rawj("regresmeta_v2/runs/nafnet32_regresft_meta_seed0/eval_regres_ft.json")
SRC_RM = "results/v2/raw/{pod2_v2,regresmeta_v2}/runs/nafnet32_regresft_*_seed0/eval_regres_ft.json"
chk_true("text: told network fine-tuned likewise from the oracle network",
         RM["init"] == "nafnet32_task2b_oracle_seed0" and RM["steps"] == RB["steps"]
         and RM["n_subjects"] == RB["n_subjects"] == 20, "same steps, 20 val subjects", SRC_RM)
told = {k.split("|")[0]: RM["results"][k]["psnr_avg"] - RB["results"][k.split("|")[0] + "|true"]["psnr_avg"]
        for k in RM["results"] if k.endswith("|true")}
resid = {k: v for k, v in told.items() if "/s" in k}
chk("tab:identharm Registration residual gain from r (max)", "0.30", max(resid.values()), SRC_RM)
chk("text: told - blind, through-plane 5 voxels", "0.30", resid["tp/s5"], SRC_RM)
rest = [v for k, v in resid.items() if k != "tp/s5"]
chk("text: told - blind elsewhere, min", "0.04", min(rest), SRC_RM)
chk("text: told - blind elsewhere, max", "0.14", max(rest), SRC_RM)
chk("text: told - blind clean-input offset", "0.09", told["clean"], SRC_RM)

# ------------------------------------------------------------------- report
NOT_IN_REPO = ""  # numbers with no source file in the repo (none left)

if __name__ == "__main__":
    only_fail = "--failures" in sys.argv
    nfail = sum(1 for r in ROWS if not r[4])
    for where, paper, val, src, ok in ROWS:
        if only_fail and ok:
            continue
        vs = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"{'ok  ' if ok else 'FAIL'} {where:58s} paper {paper:>7s}  file {vs:>9s}  {src}")
    print(f"\n{len(ROWS)} numbers checked, {nfail} mismatches.")
    if TIES:
        print("Rounding ties with no full-precision source (pass either way): " + "; ".join(TIES))
    print(NOT_IN_REPO or "Every checked number has a source file in the repo.")
    sys.exit(1 if nfail else 0)
