#!/usr/bin/env python3
"""Check the numbers printed in paper/main.tex against the result files in results/.

Reads paper/main.tex and the text/JSON result files under results/v2 and
results/data_qc (no checkpoints, no data, numpy-free). For every checked
number it prints the paper's value, the value recomputed from the file, and
the file it came from; a number passes when the file value rounds to the
paper's value (half a unit of the paper's last printed digit). The text tables
print three decimals; where a printed value ends in 5 (a tie for rounding to
two), the full-precision value from results/v2/raw (JSONs copied from the run
archives) decides. A number checked for the text must also still stand in the
text, and say() checks a whole phrase, so a stale check fails instead of
passing silently.

    python scripts/check_paper_numbers.py            # report, exit 1 on any mismatch
    python scripts/check_paper_numbers.py --failures # print mismatches only
"""
import json
import math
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
TIES = []          # ties decided by the value itself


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
    if where.startswith(("text", "caption", "abstract")) and not in_text(paper):
        ok, src = False, "NOT IN THE TEXT; " + src
    ROWS.append((where, paper, v, src, ok))


def in_text(num):
    return re.search(r"(?<![\d.])" + re.escape(num.lstrip("+-")) + r"(?![\d]|\.\d)", TEX) is not None


FLAT = " ".join(TEX.replace("~", " ").split())


def say(phrase):
    """The phrase must stand in the paper (white space and ties ignored)."""
    ROWS.append(("phrase: " + phrase[:48], "true", "found" if phrase in FLAT else "MISSING", "paper/main.tex",
                 phrase in FLAT))


def fmt(vals, nd=2, scale=1.0, sign=False, sep=" / "):
    return sep.join(f"{v * scale:{'+' if sign else ''}.{nd}f}" for v in vals)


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
    if _k in _CAL:
        for _lab, _m in (("Learned scale $b$", "b"), ("b", "b"), ("TTA", "tta"), ("LOSO", "loso")):
            FULL[f"tab:calib {_n} {_lab} coverage"] = (_CAL[_k][_m]["cov90"], _S_CAL)
            FULL[f"tab:calib {_n} {_lab} NLL"] = (_CAL[_k][_m]["nll"], _S_CAL)
            FULL[f"tab:calib {_n} {_lab} half-width"] = (_CAL[_k][_m]["width"], _S_CAL)
FULL["tab:calib Dropped b half-width"] = (_CAL["drop"]["b"]["width"], _S_CAL)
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
FULL["text: pixel corr of b, min"] = (min(v["pr_b"] for v in _UNC.values()), FULL["text: pixel corr of b, max"][1])

CTX_T, DT, DTD, GMI, PAIRS = ctx_diag("diag_ctx_test.txt")
CTX_V, DV, DVD, _, _ = ctx_diag("diag_ctx_val.txt")
SRC_CTX = "results/v2/diag_ctx_test.txt"

# Table: Task 2b grid (blind and oracle PSNR; the other columns are checked with the raw files below)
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

# MI gate files (also used below)
HT = read("hybrid_test.txt")
H = table(HT, 4)          # cond -> blind oracle a25 mi_blind gate_mi hyb gate_hyb flag mi_acc
G2 = read("hybrid_gate2.txt")
gi = G2.index("## test: PSNR")
G = table(G2[gi:], 2)     # cond -> a25 gate_hyb hyb primary safe loso_only marg_only resel
SRC_H, SRC_G = "results/v2/hybrid_test.txt", "results/v2/hybrid_gate2.txt"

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
RT1 = read("v2_restormer_task1.txt")
chk("text: Task 1 Restormer head_fov", "33.36", float(re.search(r"test\s+116\s+head_fov\s+([\d.]+)", RT1).group(1)),
    "results/v2/v2_restormer_task1.txt")
# Harm (oracle - blind at moderate severity, blind loss vs clean)
_mod = {k: DT[k]["oracle"] - DT[k]["blind"] for k in ("motion/mod", "bias/mod", "rician/mod", "ghosting/mod")}
chk("text: oracle-blind at moderate severity, max (bias)", "0.13", _mod["bias/mod"], SRC_CTX)
chk_true("text: bias has the largest gain at moderate severity", max(_mod, key=_mod.get) == "bias/mod", "", SRC_CTX)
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
for k, p in (("misalign1", "1.27"), ("misalign2", "3.00"), ("misalign3", "3.83")):
    chk(f"text: a25-b25 {k}", p, DTD["a25-b25"][k][0], SRC_CTX)

# Example figure (stored PSNRs)
EX = json.loads(read("examples/examples.json"))
SRC_EX = "results/v2/examples/examples.json"
mis = EX["conditions"]["misalign2"]
for key, p in (("conf", "38.05"), ("blind", "34.45"), ("or_true", "36.82"), ("a25_good", "37.08")):
    chk(f"figs 1 and 3: example misalign2 {key} (stored)", p, mis["psnr_stored"][key], SRC_EX)
chk_true("figs: |CPU - stored| PSNR of the example images <= 0.02",
         max(abs(v) for c in EX["conditions"].values() for v in c["psnr_diff"].values()) < 0.025, "", SRC_EX)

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
                 ("motion/sev", "0.41", "0.03")):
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

# Robustness: seeds of the correction (matcher seeds 0-2, a25 seeds 0-1)
SD = json.loads(read("lsm_seeds.json"))
SRC_SEED = "results/v2/lsm_seeds.json"
SP, S15 = SD["pairs"], SD["mean15"]
MIS3 = ("misalign1", "misalign2", "misalign3")
PAIRS = [f"l{i}_a{j}" for j in (0, 1) for i in (0, 1, 2)]
chk_true("text: six pairs of seeds, 15 conditions each",
         sorted(SP) == sorted(PAIRS) and all(len(SP[p]["lsm"]) == 15 for p in PAIRS), str(len(SP)), SRC_SEED)
say("Over matcher seeds 0--2 the gain over a25 is $+2.01$ / $+2.59$ / $+3.08$ dB at 1 / 2 / 3 slices")


def _d(p, k, ref):
    return SP[p]["lsm"][k]["diff"]["lsm_tb-" + ref]


for k, p_ in zip(MIS3, ("2.01", "2.59", "3.08")):
    chk(f"text: gain over a25, mean of matcher seeds, {k}", p_, st.mean(_d(p, k, "a25")[0] for p in PAIRS[:3]), SRC_SEED)
_sd = max(st.stdev([SP[p]["lsm"][k]["psnr"]["lsm_tb"] for p in PAIRS[:3]]) for k in SP["l0_a0"]["lsm"])
say("with an SD of the PSNR of at most 0.004 dB in every condition")
chk_true("text: SD over matcher seeds <= 0.004 dB everywhere", _sd <= 0.004, f"{_sd:.4f}", SRC_SEED)
say("changes these gains by at most 0.02 dB and the mean of gated MI by 0.01 dB")
_dg = max(abs(_d(f"l{i}_a1", k, "a25")[0] - _d(f"l{i}_a0", k, "a25")[0]) for i in (0, 1, 2) for k in MIS3)
chk_true("text: a25 seed changes the gains by <= 0.02 dB", _dg <= 0.02, f"{_dg:.4f}", SRC_SEED)
chk("text: a25 seed changes the mean of gated MI", "0.01", S15["l0_a1"]["primary"] - S15["l0_a0"]["primary"], SRC_SEED)
S1 = read("hybrid_gate2_seed1.txt")
si = S1.index("## test: PSNR")
hdr_cols = S1[si:].splitlines()[1].split()[1:]
chk_true("text: gated MI with a25 seed 1 agrees with hybrid_gate2_seed1.txt",
         abs(table(S1[si:], 2)["mean(15)"][hdr_cols.index("primary")] - S15["l0_a1"]["primary"]) <= 0.0006,
         f"{S15['l0_a1']['primary']:.4f}", "results/v2/hybrid_gate2_seed1.txt")
NINE = [f"m{m}_f{f}" for m in (1, 2, 3) for f in ("0.10", "0.25", "0.50")]
_mb = [min(SP[p]["block"][s]["lsm_tb-potts"][0], SP[p]["block"][s]["lsm_tb-primary"][0]) for p in PAIRS for s in NINE]
_lb = [min(SP[p]["block"][s]["lsm_tb-potts"][1], SP[p]["block"][s]["lsm_tb-primary"][1]) for p in PAIRS for s in NINE]
say("In all six pairs of seeds the matcher beats the better MI policy, by at least 0.055 dB, "
    "when at most half of the series is displaced")
chk_true("text: margin over the better MI policy >= 0.055 dB, CI above 0, all pairs",
         0.055 <= min(_mb) < 0.056 and min(_lb) > 0, f"{min(_mb):.4f}", SRC_SEED)
say("It beats gated MI in every condition in five pairs; in the sixth, the CI of the margin at an offset "
    "of 0.5 slice ($+0.008$ dB) includes zero")
_no = [(p, k) for p in PAIRS for k in SP[p]["lsm"] if _d(p, k, "primary")[1] <= 0]
chk_true("text: one pair and one condition where the CI includes 0", _no == [("l2_a1", "misalign_f05")], str(_no), SRC_SEED)
chk("text: that margin", "0.008", _d("l2_a1", "misalign_f05", "primary")[0], SRC_SEED)
say("the Restormer networks were trained with one seed, and a25 with two")

# Robustness: Restormer
RG = read("v2_restormer_gating.txt")
rt = RG.split("===== gating_test_restormer")[1]
rl = rt.splitlines()
rpol = table(rt, rl.index(next(l for l in rl if l.strip().startswith("policy"))) + 1)
rsh = table(rt, rl.index("share of the oracle gain recovered (misalignment only)") + 1)
SRC_R = "results/v2/v2_restormer_gating.txt (test)"
chk("text: Restormer blind clean", "33.18", rpol["blind"][0], SRC_R)
chk("text: Restormer oracle clean", "33.27", rpol["oracle_true"][0], SRC_R)
for i, pg in enumerate(("1.55", "3.43", "4.55")):
    chk(f"text: Restormer oracle gain misalign{i+1}", pg, rpol["oracle_true"][1 + i] - rpol["blind"][1 + i], SRC_R)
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
    for j, (m, q) in enumerate((("blind", "ssim_avg"), ("oracle", "ssim_avg"), ("blind", "lpips_avg"),
                                ("oracle", "lpips_avg"))):
        chk(f"tab:grid {cells[0]} {m} {q}", nums(cells[4 + j])[0], E2[m][k][q], SRC_E2)
    if cells[0] == "Dropped source":
        chk("tab:grid Dropped source blind", nums(cells[1])[0], b, SRC_E2)
        chk("tab:grid Dropped source oracle", nums(cells[2])[0], o, SRC_E2)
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
for s, p in zip((1, 5), ("32.51", "30.45")):
    chk(f"text: registration residual through-plane s{s}", p, RR["results"][f"tp/s{s}|true"]["psnr_avg"], SRC_RR)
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
chk("text: told - blind, through-plane 5 voxels", "0.30", resid["tp/s5"], SRC_RM)
rest = [v for k, v in resid.items() if k != "tp/s5"]
chk("text: told - blind elsewhere, min", "0.04", min(rest), SRC_RM)
chk("text: told - blind elsewhere, max", "0.14", max(rest), SRC_RM)
chk("text: told - blind clean-input offset", "0.09", told["clean"], SRC_RM)

# ------------------------------------------------- correction: matcher and MI baselines
FM = json.loads(read("full_mi.json"))
FT, FL, FB = FM["test"], FM["test"]["lsm"], FM["test"]["block"]
VM = json.loads(read("volume_mi.json"))["test"]
LX = json.loads(read("lsm_example.json"))
SRC_F, SRC_V, SRC_LX = "results/v2/full_mi.json", "results/v2/volume_mi.json", "results/v2/lsm_example.json"
MIS = ("misalign1", "misalign2", "misalign3")
FRAC = ("misalign_f05", "misalign_f15", "misalign_f25")
ART = [k for k in FL if "/" in k]
PB = json.loads(read("published_test.json"))
SRC_PB = "results/v2/published_test.json"
AG, NB = "aginet_task2b_blind_seed0", "nafnet32_task2b_blind_seed0"
row15 = {k: v for k, v in _ROW.items() if k not in ("Rician", "Motion", "Bias field", "Ghosting") and "," not in k[:9]}
col = {}
for cells in tex_table("final"):
    name = cells[0]
    if name.startswith("Mean of 15"):
        for j, lab in enumerate(("blind", "oracle", "AGI-Net", "AGI-Net LSM", "a25", "MI slice", "MI slice gated",
                                 "MI series", "LSM")):
            assert len(col[lab]) == 15
            chk(f"tab:final mean {lab}", nums(cells[1 + j])[0], st.mean(col[lab]), SRC_F + " + " + SRC_V)
        continue
    k = _ROW[name]
    x, v = FL[k], VM["conditions"][k]
    full = "volf" in x["psnr"]        # every slice pooled (clean and offsets); else the evaluated half
    vals = dict(blind=x["psnr"]["blind"], oracle=x["psnr"]["oracle"])
    vals.update({"AGI-Net": PB[k][AG]["alone"], "AGI-Net LSM": PB[k][AG]["lsm"], "a25": x["psnr"]["a25"]})
    vals.update({"MI slice": v["psnr"]["hyb"], "MI slice gated": x["psnr"]["primary"],
                 "MI series": x["psnr"]["volf"] if full else v["psnr"]["vol"], "LSM": x["psnr"]["lsm_tb"]})
    for j, (lab, val) in enumerate(vals.items()):
        col.setdefault(lab, []).append(val)
        chk(f"tab:final {name} {lab}", nums(cells[1 + j].replace("$^{\\dagger}$", ""))[0], val,
            SRC_PB if lab.startswith("AGI") else SRC_V if lab == "MI slice" or (lab == "MI series" and not full) else SRC_F)
    ds = [x["diff"]["lsm_tb-a25"]]
    if k not in FRAC:
        d = v["diff"]["lsm_tb"]
        ds.append(x["diff"]["lsm_tb-volf"] if full else [-d[0], -d[2], -d[1]])
    else:
        chk_true(f"tab:final {name}: no difference to the series MI given", cells[11] == "---", cells[11], "paper")
        ap = [FT["whole"][k][q] for q in ("approx_good",)]
        chk_true(f"tab:final {name}: share with the slice-wise PSNR standing in is 25-49 %",
                 all(0.245 <= a <= 0.495 for a in ap), fmt(ap, 3), SRC_F)
    for j, d in enumerate(ds):
        c = cells[10 + j]
        chk(f"tab:final {name} LSM-{('a25', 'MI series')[j]}", nums(c.replace("$^{\\circ}$", ""))[0], d[0], SRC_F)
        chk_true(f"tab:final {name} LSM-{('a25', 'MI series')[j]} significance mark",
                 (d[1] > 0 or d[2] < 0) == ("circ" not in c), f"CI [{d[1]:+.3f},{d[2]:+.3f}]", SRC_F)

# a published network (AGI-Net), alone and behind the matcher
_ls = {n: [PB["clean"][n]["alone"] - PB[k][n]["alone"] for k in MIS] for n in (AG, NB)}
for n, ps in ((AG, ("3.30", "5.63", "6.95")), (NB, ("3.26", "5.57", "6.87"))):
    for k, p_, v_ in zip(MIS, ps, _ls[n]):
        chk(f"text: loss of {n.split('_')[0]} under {k}", p_, v_, SRC_PB)
say("3.30 / 5.63 / 6.95 dB at 1 / 2 / 3 slices, against 3.26 / 5.57 / 6.87 dB")
chk("text: AGI-Net minus blind network, clean", "0.10", PB["clean"][AG]["alone"] - PB["clean"][NB]["alone"], SRC_PB)
say("It is 0.10 dB better on clean inputs")
say("both networks come within 0.015 dB of their clean PSNR and lose at most 0.008 dB under the artifacts")
_wc = max(PB["clean"][n]["alone"] - PB[k][n]["lsm"] for n in (AG, NB) for k in MIS)
chk_true("text: with the matcher within 0.015 dB of clean", 0 < _wc <= 0.015, f"{_wc:.4f}", SRC_PB)
_wa = min(PB[k][n]["lsm-alone"][0] for n in (AG, NB) for k in ART)
chk_true("text: loss under the artifacts <= 0.008 dB", -0.008 <= _wa < 0, f"{_wa:.4f}", SRC_PB)
_ad = [FL[k]["psnr"]["lsm_tb"] - PB[k][n]["lsm"] for n in (AG, NB) for k in MIS]
say("the context and anchor code of a25 add 0.06--0.16 dB")
chk("text: a25 over the 2D networks behind the matcher, min", "0.06", min(_ad), SRC_PB)
chk("text: a25 over the 2D networks behind the matcher, max", "0.16", max(_ad), SRC_PB)
say("a published network built for it loses 3.3--6.9 dB")
chk("abstract: loss of the published network, min", "3.3", min(_ls[AG]), SRC_PB)
chk("abstract: loss of the published network, max", "6.9", max(_ls[AG]), SRC_PB)
chk_true("the blind network's stored PSNR is reproduced (item, max)",
         max(PB[k]["check_nafnet_blind"] for k in PB) < 0.05, f"{max(PB[k]['check_nafnet_blind'] for k in PB):.3f}", SRC_PB)
say("One published method was retrained, AGI-Net")

G3 = lambda key, ks=MIS, part=None: [(FL[k] if part is None else FL[k][part])["diff"][key][0] for k in ks]
P3 = lambda key, ks=MIS: [FL[k]["psnr"][key] for k in ks]
clean_a25 = FL["clean"]["psnr"]["a25"]


def say_vals(tmpl, *vals):
    """tmpl with the file values put in; the result must stand in the paper."""
    say(tmpl.format(*vals))


# matcher
acc = [100 * FL[k]["acc"] for k in MIS]
say_vals("It picks the right slice for {:.1f}\\% / {:.1f}\\% / {:.1f}\\% of items at 1 / 2 / 3 slices, {:.1f}\\% on clean inputs "
         "and at least {:.1f}\\% under the artifacts", *acc, 100 * FL["clean"]["acc"], 100 * min(FL[k]["acc"] for k in ART))
say_vals("a25 then reaches {:.2f} / {:.2f} / {:.2f} dB, against {:.2f} dB on clean inputs", *P3("lsm_tb"), clean_a25)
say_vals("a gain of {:.2f} / {:.2f} / {:.2f} dB over a25 alone", *G3("lsm_tb-a25"))
other = {k: FL[k]["diff"]["lsm_tb-a25"][0] for k in ["clean"] + ART}
wk = min(other, key=other.get)
chk_true("text: largest loss of the matcher is severe ghosting", wk == "ghosting/sev", wk, SRC_F)
say_vals("it loses at most {:.3f} dB in the other conditions (severe ghosting)", -other[wk])
say_vals("At offsets of 1.5 and 2.5 slices the gain is {:.2f} and {:.2f} dB, but at half a slice {:.2f} dB",
         *G3("lsm_tb-a25", FRAC[1:]), *G3("lsm_tb-a25", FRAC[:1]))
best = max(max(FL[k]["psnr"].values()) for k in FRAC)
chk_true("text: every policy stays at least 1.2 dB below clean inputs at fractional offsets", clean_a25 - best >= 1.2,
         f"{clean_a25 - best:.3f}", SRC_F)
say("every policy stays at least 1.2 dB below clean inputs")
chk_true("text/abstract: within 0.02 dB of aligned inputs at whole offsets",
         clean_a25 - min(P3("lsm_tb")) <= 0.02, f"{clean_a25 - min(P3('lsm_tb')):.4f}", SRC_F)
# MI per slice
vc = VM["conditions"]
say_vals("NMI picks the right slice for only {:.0f}\\% / {:.0f}\\% / {:.0f}\\% of items at 1 / 2 / 3 slices",
         *[100 * vc[k]["acc_slice"] for k in MIS])
say_vals("when T1 is the anchor and PD the re-selected source ({:.0f}\\% on clean inputs; the matcher {:.1f}\\%)",
         100 * vc["clean"]["acc_by_pair"]["T1<-PD"][0], 100 * FL["clean"]["acc_by_pair"]["T1<-PD"])
mc = {k: vc[k]["psnr"]["a25"] - vc[k]["psnr"]["hyb"] for k in ["clean"] + ART}
say_vals("wrong picks cost {:.2f} dB on clean inputs and {:.2f}--{:.2f} dB under the artifacts", mc["clean"],
         min(mc[k] for k in ART), max(mc[k] for k in ART))
gc = max(vc[k]["psnr"]["a25"] - vc[k]["psnr"]["primary"] for k in ["clean"] + ART)
say_vals("The gate limits this cost to {:.2f} dB, but re-selects only {:.0f}\\% of the items at 1 slice", gc,
         100 * G["m1"][7])
chk_true("text: matcher better than gated MI in all 15 conditions",
         len(FL) == 15 and all(FL[k]["diff"]["lsm_tb-primary"][1] > 0 for k in FL), f"{len(FL)} conditions", SRC_F)
say_vals("The matcher is better than gated MI in all 15 conditions, by {:.2f} / {:.2f} / {:.2f} dB", *G3("lsm_tb-primary"))
chk("text: gate threshold on LOSO", "0.222", _SEL["t"], _S_H2)
chk("text: gate threshold on the MI margin", "0.0043", _SEL["delta"], _S_H2)
# MI per series
nser = 116 * 3 * 2
right = round(FT["whole"]["clean"]["acc_series"] * nser)
say_vals("One offset per series is right for {} of {} clean series and {:.1f}\\% of the items at 1--3 slices", right, nser,
         100 * FT["whole"]["misalign1"]["acc"])
chk_true("text: 99.9 % of the items at each offset", all(round(100 * FT["whole"][k]["acc"], 1) == 99.9 for k in MIS),
         fmt([FT["whole"][k]["acc"] for k in MIS], 4), SRC_F)
chk_true("text: series MI equals clean inputs at 1-3 slices", all(abs(v - clean_a25) < 0.005 for v in P3("volf")),
         fmt(P3("volf"), 3), SRC_F)
dv = [-v for v in G3("lsm_tb-volf")]
say_vals("The matcher is {:.3f}--{:.3f} dB below", min(dv), max(dv))
# T1 displaced, wrong anchor
say_vals("the matcher gains {:.2f} / {:.2f} / {:.2f} dB over a25 at 1 / 2 / 3 slices, and gated MI {:.2f} / {:.2f} / {:.2f} dB",
         *G3("lsm_tb-a25", part="t1"), *[FL[k]["t1"]["psnr"]["primary"] - FL[k]["t1"]["psnr"]["a25"] for k in MIS])
say_vals("PSNR is {:.1f} / {:.1f} / {:.1f} dB below the blind network", *[-FL[k]["wrong_anchor"]["lsm_tb-blind"][0] for k in MIS])
say_vals("({:.1f}\\% of the misaligned items displace T1", 100 * int(re.search(r"n\s+(\d+) acc", read("volume_mi.txt").split(
    "## test: only items with T1 displaced")[1]).group(1)) / 31149)
# detection by the correction's scores
det2 = VM["detection"]
say_vals("the margin of the MI pick has an AUROC of {:.3f} / {:.3f} / {:.3f} at 1 / 2 / 3 slices",
         *[det2[k]["margin"]["auroc"] for k in MIS])
au = [FL[k]["auroc_1-p0"] for k in MIS]
chk_true("text: matcher AUROC exceeds 0.998 at 1-3 slices", min(au) > 0.998, fmt(au, 4), SRC_F)
up2 = lambda v: math.ceil(100 * v) / 100         # printed as an upper bound, so rounded up
say_vals("Both are blind to the artifacts (at most {:.2f} and {:.2f})", up2(max(det2[k]["margin"]["auroc"] for k in ART)),
         up2(max(FL[k]["auroc_1-p0"] for k in ART)))
# part of a series displaced
B = lambda m, f: FB[f"m{m}_f{f:.2f}"]
half = lambda c: [B(m, .5)["psnr_all"][c] for m in (1, 2, 3)]
say_vals("one offset per series reaches {:.2f} / {:.2f} / {:.2f} dB for blocks displaced by 1 / 2 / 3 slices, no better than "
         "a25 without correction ({:.2f} / {:.2f} / {:.2f} dB)", *half("whole"), *half("a25"))
say_vals("reaches {:.2f} / {:.2f} / {:.2f} dB. The errors", *half("potts"))
N15 = vc["clean"]["acc_by_N"]
say_vals("pooling 15 consecutive evaluated slices raises the accuracy of MI only from {:.0f}\\% to {:.0f}\\%",
         100 * N15["1"], 100 * N15["15"])
allb = [b["psnr_all"]["lsm_tb"] for k, b in FB.items() if k != "clean"]
say_vals("stays at {:.2f}--{:.2f} dB whatever the size of the block", min(allb), max(allb))
nine = [B(m, f) for m in (1, 2, 3) for f in (.1, .25, .5)]
pot, gat9 = [b["lsm_tb-potts"] for b in nine], [b["lsm_tb-primary"] for b in nine]
pt1, gt1 = [b["lsm_tb-potts_t1"] for b in nine], [b["lsm_tb-primary_t1"] for b in nine]
rng = lambda d: (min(v[0] for v in d), max(v[0] for v in d))
say_vals("it is {:.2f}--{:.2f} dB better than the smoothed path and {:.2f}--{:.2f} dB better than gated MI", *rng(pot), *rng(gat9))
say_vals("the advantages shrink to {:.2f}--{:.2f} and {:.2f}--{:.2f} dB", *rng(pt1), *rng(gt1))
chk_true("text: every interval of the nine cases excludes zero", all(v[1] > 0 for d in (pot, gat9, pt1, gt1) for v in d),
         f"smallest lower bound {min(v[1] for d in (pot, gat9, pt1, gt1) for v in d):.3f}", SRC_F)
bestmi = [min(a[0], b[0]) for a, b in zip(pot, gat9)]
chk_true("abstract: best MI policy of each case is gated or smoothed MI",
         all(max(b["psnr_all"][c] for c in ("slice", "primary", "whole", "potts")) == max(
             b["psnr_all"]["primary"], b["psnr_all"]["potts"]) or b["psnr_all"]["slice"] - b["psnr_all"]["potts"] < 0
             for b in nine), "", SRC_F)
say_vals("the matcher is {:.2f}--{:.2f} dB better than the best mutual-information policy", min(bestmi), max(bestmi))
say_vals("summed NMI minus {:.2f} per change of offset and {:.3f} per non-zero offset", FM["lam"], FM["mu"])
say_vals("({:.2f} M parameters", LX["params"] / 1e6)
chk_true("fig 1: the matcher picks +2 on the example", LX["misalign2"]["pick"] == 2, str(LX["misalign2"]["pick"]), SRC_LX)
chk("figs 1 and 3: LSM + a25 on the example", "38.05", FT["example"]["misalign2"]["psnr_lsm_good"], SRC_F)
ca = [DT[k]["blind"] - DT[k]["always"] for k in ["clean"] + ART]
say_vals("but costs {:.1f}--{:.1f} dB on clean and artifact inputs", min(ca), max(ca))
da = [clean_a25 - v for v in P3("a25")]
say_vals("a25 stays {:.1f}--{:.1f} dB below its clean-input PSNR", min(da), max(da))
# abstract
say_vals("Knowing the source's reliability adds at most {:.1f} dB of peak signal-to-noise ratio under image artifacts but "
         "{:.1f}--{:.1f} dB under misalignment", max(_CTX[k]["oracle_true"] - _CTX[k]["blind"] for k in _CTX if "/" in k),
         *[_CTX[k]["oracle_true"] - _CTX[k]["blind"] for k in ("misalign1", "misalign3")])
say("the oracle recovers 1.29 / 2.93 / 3.94 dB at 1 / 2 / 3 slices")
for k, p_ in zip(MIS, ("1.29", "2.93", "3.94")):
    chk(f"text: oracle-blind {k}", p_, _CTX[k]["oracle_true"] - _CTX[k]["blind"], _S_CTX)
say("A per-pixel uncertainty calibrated on clean data covers 87--93\\% of nominal 90\\% intervals")
E2c = E2["blind"]["clean"]
say_vals("(blind network, clean: {:.2f}, {:.2f} and {:.2f} dB for PD, T2 and T1)", E2c["psnr_pd"], E2c["psnr_t2"], E2c["psnr_t1"])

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
        print("Rounding ties (file value within 1e-6 of half a printed unit; checked by eye): " + "; ".join(TIES))
    print(NOT_IN_REPO or "Every checked number has a source file in the repo.")
    sys.exit(1 if nfail else 0)
