# Where the paper's numbers come from

For every table, figure and quoted number in `paper/main.tex`: the file it is read from,
the script that wrote that file, and where the underlying per-item outputs are kept.
"Volume" means the RunPod network volume `ccmri-v2-archive`, `/ccmri_v2/` (archive list
and hashes in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md#archives-on-the-runpod-network-volume)).
`runs/` paths are relative to the project root on the pods and are inside those archives.

**Automatic check.** `python scripts/check_paper_numbers.py` reads `main.tex` and the files
below and compares 545 numbers (all of Tables II, III (blind/oracle), V, VI, VII and most
in-text numbers); the latest report is `results/paper_number_check.txt`. On 2026-12-10:
543 agree, 2 do not (items 1 and 4 below). Run it again after every edit of the paper.

## Open items before submission

1. **Table VII, "Offset 1.5 slices", last column:** the paper has $+0.84$; the bootstrap
   mean, computed before rounding as the Methods state, is $+0.83$
   (`hybrid_gate2.txt`, block "test primary-oracle_true"). $+0.84$ came from subtracting
   the rounded table entries (30.99 - 30.15).
2. **Robustness, registration residual:** 32.51 / 31.87 / 31.28 / 30.45 and 32.59 / 32.29 /
   31.85 dB come from `finetune_regres.py`'s built-in evaluation, which uses the first 20
   **validation** subjects (`--eval-subjects 20`), not the test split. The paragraph should
   say so (the Results section says "test unless stated").
3. **Robustness, seeds:** "the blind network's PSNR varies by at most 0.04 dB" is the SD
   over seeds 0-2 (largest 0.043, severe bias); the max-min range reaches 0.08 dB. Suggest
   "has an SD of at most 0.04 dB".
4. **Robustness, Restormer:** the identification guess is 0.505 / 0.505 / 0.508 at 1 / 2 / 3
   slices on test; the paper's "(0.505)" could read "(0.505-0.508)".
5. **Table I (corruption RMSE):** the values were measured on 2026-12-01 with the
   corruption calibration on data-v1 validation slices, before the switch to v2, and the
   printout was not archived. Re-run `scripts/calibrate_corruptions.py` on the v2 slices
   (CPU, about a minute on a pod with `slices_v2.tar`) and commit the output.
6. **Volume-only sources:** the numbers marked "volume" below have no text summary in
   `results/`. When a pod is next up, extract them into `results/v2/` (a CPU pod suffices:
   the JSON files are inside the archives).

## Tables

Numbering follows the order of the floats in `main.tex`.

| Table | Content | Source in the repo | Written by | Per-item / raw |
| --- | --- | --- | --- | --- |
| I `tab:corruptions` | Corruption families, source RMSE per level | none (see open item 5) | `scripts/calibrate_corruptions.py` | not archived |
| II `tab:census` | Through-plane offset v1 vs v2 | `results/data_qc/t1_offset_census_v1_unbiased.txt`, `t1_offset_census_v2.txt` | `scripts/t1_offset_census.py` | `splits/` QC records |
| III `tab:grid` | Task 2b grid: blind / oracle / inferred, test; oracle - blind on val in brackets | blind and oracle: `results/v2/diag_ctx_test.txt` (columns `blind`, `oracle_`); val brackets: `diag_ctx_val.txt`. Dropped-source row and Inferred column: volume | `eval_task2.py` -> `runs/nafnet32_task2b_{blind,oracle,inferred}_seed0/eval_task2_test.json`; `eval_ctx.py` + `scripts/diag_ctx.py` | `pod2_v2.tar` |
| IV `tab:identharm` | When does reliability help | severe/moderate: `diag_ctx_test.txt`; motion over 3 seeds: `v2_s0_test_tables.txt` (gating_test_s0) + `gating_test_seed{1,2}.json`; mild level and registration residual (v1): volume / v1 runs | as above | `pod2_v2.tar`, `pod1_v2.tar` |
| V `tab:calib` | Interval calibration, test | `results/v2/v2_s0_test_tables.txt`, block `calib_all_s0`, "TEST: fit on all val clean" | `calib_analysis.py --run nafnet32_unc_blind_seed0` | `runs/nafnet32_unc_blind_seed0/calib_analysis.json` (`pod2_v2.tar`) |
| VI `tab:gating` | Fixed reference contrast: blind / always flag / gate | `results/v2/diag_ctx_test.txt` (columns `blind`, `always_`, `gate_fl`; same values as `anchor_test` block of `v2_s0_test_tables.txt`). Off misalignment these average both anchors | `eval_anchor.py`, `eval_ctx.py` | `runs/anchor_test_ft.json`, `runs/ctx_test.json` (`pod2_v2.tar`) |
| VII `tab:final` | Correction given the anchor | 2D blind, 2D oracle, gated MI: `results/v2/hybrid_test.txt` (PSNR table); a25, ungated, LOSO gate, confidence gate and the 15-condition means: `results/v2/hybrid_gate2.txt` ("test: PSNR"); last two columns and the significance marks: `hybrid_gate2.txt` blocks "test primary-a25" and "test primary-oracle_true". Means of blind / oracle / gated MI: mean of the 15 rows of `hybrid_test.txt` | `eval_ctx.py --hybrid a25`, `scripts/mi_margin.py`, `scripts/fit_reselect_gate.py` | `hyb_v2.tar`, `gate2_v2.tar` |

## Figures

| Figure | Content | Data | Drawing code |
| --- | --- | --- | --- |
| 1 `fig:pipeline` | Detect / re-select / a25 on one test item | `results/v2/examples/examples.json` (LOSO, NMI of the 7 candidates, margin, PSNR, lambda, delta) and `examples.npz` (image crops; volume, `examples_v2.tar.xz`) | `paper/figures/src/fig_pipeline.py` |
| 2 `fig:dq` | (a) AUROC of b / LOSO / TTA, (b) 90% coverage | `v2_s0_test_tables.txt`: `unc_test_s0` DETECTION block (a), `calib_all_s0` TEST block (b) | `paper/figures/src/fig_detect_quantify.py` |
| 3 `fig:correction` | Gain over the 2D blind network | `diag_ctx_test.txt` (blind, oracle, a25, gated MI) and `hybrid_gate2.txt` (confidence gate, "primary") | `paper/figures/src/fig_correction.py` |
| 4 `fig:examples` | Outputs and error maps, misalign 2 and severe Rician | `examples.json` (stored PSNRs, gate decisions, selection rule) and `examples.npz` | `paper/figures/src/fig_examples.py`; arrays from `scripts/dump_examples.py` |

The drawing code is copied from the compute notebook in which the PDFs were made; it uses
that environment's figure-style helpers, which are not in this repo (see the header of each
file). `fig_overview.pdf` in `paper/figures/` is the old Fig. 1 and is no longer used.

## Numbers in the text, by section

**Abstract.** AUROC 0.87-0.99, 87-93% coverage, accuracy 0.50-0.51, 90-100% of the oracle's
gain, at most 0.4 dB, +0.73 to +2.73 dB and at most 0.13 dB: summaries of the Results numbers
below (same files). "About 2 dB": data v2 vs v1 at equal epochs (see Data).

**Introduction.** Clinical statistics (54%, 7.5% / 29.4%, 4.8% of 85,349, 19.5%, 7.9% /
2.0%): from the cited papers, recorded with their sources in `notes/intro-stats.md`.
Contribution 3 (up to 2.73 dB, at most 0.13 dB): `hybrid_gate2.txt`. Contribution 4
(0.3-0.4 slice): census.

**Data.** Cohort counts (581 / 577 / 403 / 58 / 116, sites): `notes/caveats-and-limitations.md`
item A3 and `splits/`. 10,383 test slices = 31,149 items / 3 targets (`n 31149` in every
result file). Census numbers (0.32-0.39, 48-100%, 0.58 deg, 0.77 mm, -0.01 slice, SD 0.07):
`results/data_qc/t1_offset_census_v1_unbiased.txt` and `t1_offset_census_v2.txt` (last
comment line for rotation and translation). "+2.1-2.3 dB at equal training length": per-epoch
validation PSNR of the v1 runs (`results/<run>/metrics.jsonl`, `results/v1_archive/*_epochs.log`)
against the v2 runs (`metrics.jsonl` inside `pod1_v2.tar` / `pod2_v2.tar`); no single summary
file.

**Methods.** tau = 0.256: `v2_s0_test_tables.txt` (gating_test_s0, "tau = 0.2560 (from
runs/gating_val.json)"). lambda = 0.222, delta = 0.0043: `hybrid_gate2.txt` ("primary").

**Results, clean inputs.** Task 1 (33.36, 32.925 +- 0.001, 32.649 +- 0.017; head mask 32.47 /
32.12 / 31.83): `results/v2/task1_v2_summary.txt` (split=test, mask=head_fov and head) and
`results/v2/v2_restormer_task1.txt`.

**Results, when does side information help.** 3.3-6.9 dB loss, 28.85 (dropped), oracle gains
1.29 / 2.93 / 3.94 and the moderate-level gains: `diag_ctx_test.txt` (28.85: volume, Table
III). Mild level "within 0.06 dB": volume (`eval_task2_test.json`). Counterfactual reliability
(30.47 / 29.80 / 29.50; 30.34 / 29.80 / 29.34; 29.47 / 28.90 / 28.93; 29.21 / 27.12 / 26.03;
26.93 / 23.08 / 21.30; 90 / 100 / 96%): volume,
`runs/nafnet32_task2b_oracle_seed0/eval_rcf_test_head_fov.json` (`eval_r_counterfactual.py
--split test`, `pod2_v2.tar`).

**Results, detect and quantify.** AUROC (0.866 / 0.975 / 0.993, 1.000, 0.928; pooled 0.814 /
0.641 / 0.594), Spearman (0.906 / 0.831 / 0.319), pixel correlation (0.45-0.50, about 0.30):
`v2_s0_test_tables.txt`, `unc_test_s0` blocks DETECTION and LOCALISATION. Coverage
(0.874-0.932; TTA 0.831 / 0.778 / 0.744) and NLL: `calib_all_s0` TEST block. Ovadia and
Gustafsson numbers: the cited papers.

**Results, resolve.** Alarm rates (8.2%, 46.8 / 91.3 / 99.3%, 69%), recovered shares (53 / 94 /
96%, 90 / 100 / 96%, -2 / 8 / 15%), guess accuracy (50.4 / 50.5 / 50.7%; 95 / 66 / 55 / 68%):
`v2_s0_test_tables.txt`, `gating_test_s0`. Gate vs blind (0.01-0.10, -0.70): `diag_ctx_test.txt`.
Designation cost (0.10, 0.40, 0.35 dB, validation): volume, `runs/designation_val.json`
(`eval_designation.py --split val`). Wrong vs right flag at 3 slices on validation (21.56 vs
29.22 dB): volume, `runs/gating_val.json` (`always_anchor_wrong` / `always_anchor`); the test
values (21.58 vs 29.34) are in `gating_test_s0`.

**Results, correct.** 2D anchor (+0.96 / +2.50 / +3.32, 74 / 85 / 84%, control +0.03 / +0.01 /
+0.01, 0.03-0.14): `v2_s0_test_tables.txt`, `anchor_test` ("anchor_net-blind", per-condition
lines). MI re-selection (31.55 / 31.56 / 31.99, 1.1-2.5 dB, 82 / 91 / 57%, 0.9 and 0.8-1.2 dB,
gated MI vs a25): `diag_ctx_test.txt` (PSNR table, "MI diagnosis", "gated MI"). 2.5D context
(12 of 15, +0.09 / +0.19 / +0.00 [-0.02, +0.02], -0.07, a2d +0.06 to +0.32, b25 - blind +0.05
to +0.21, a25 - b25): `diag_ctx_test.txt` ("diff mean[lo,hi]" rows). Hybrid and confidence gate
(32.00 / 32.00 / 32.30, -0.61, -0.56 to -1.10, 18%, +0.18 to +0.69, 69%, 71-74%):
`hybrid_test.txt` (PSNR table and blocks "hyb-a25", "hyb-mi_blind"); (+0.73 / +1.87 / +2.73,
+0.71 / +1.38, -0.13, -0.91, 54 / 92 / 97%, 0.9%, 1.4-8.1%, +0.82 / +2.06 / +2.73, -0.13 to
+0.16, +0.18 to +1.12, 31.65 / 31.56 / 31.35 / 31.20, 31.64 / 31.56, within 0.05):
`hybrid_gate2.txt` ("test: PSNR" with columns `primary`, `safe`, `loso_only`, `marg_only`,
`resel`, and the "test primary-..." blocks). Example item (38.05 / 34.45 / 36.82 / 37.08, at
most 0.02 dB, 2.3 percentile points): `results/v2/examples/examples.json`
(`psnr_stored`, `psnr_diff`, `gain_rank`).

**Results, robustness.** Seeds 0-2 (+1.28 / +2.91 / +3.92, +0.41 +- 0.03, +0.24 +- 0.02, +0.05 +-
0.03, -0.01, tau 0.253-0.257, guess 0.50-0.51): `v2_s0_test_tables.txt` (gating_test_s0) and
`results/v2/gating_test_seed{1,2}.json` (mean and SD over the three seeds). Second seed for
the correction (lambda 0.2265, delta 0.00425, +0.69 / +1.86 / +2.74, +0.82 / +2.07 / +2.75,
+0.71 / +1.40, -0.13, 31.66 / 31.21, at most 0.03): `results/v2/hybrid_gate2_seed1.txt`; the
best validation PSNR of a25 (difference 0.002 dB: 31.4961 vs 31.4942) is from the two runs'
`train.log` (volume: `seed1hyb_v2.tar`, `pod2_v2.tar`). Restormer (33.18 / 33.27, +1.55 / +3.43
/ +4.55, 29.59 / 27.13 / 25.75, 0.246, 7.3% and 49 / 94 / 99.8%, 0.505, 57 / 96 / 96%, -1 / 10 /
17%): `results/v2/v2_restormer_gating.txt`, test section. Registration residual: volume,
`runs/nafnet32_regresft_blind_seed0/eval_regres_ft.json` (`pod2_v2.tar`; 20 validation
subjects, open item 2).

**Discussion.** v1 comparison (AUROC 0.70 / 0.87 / 0.94; gating 26 / 62 / 73%): from the v1
test runs of 2026-12-04, recorded in the project notes at the time; the v1 run directories
were on pods 1-2 under `runs_v1/` and are not in `results/` (`results/v1_archive/` holds v1
validation only, where gating recovers 19 / 63 / 73%).

**Limitations.** Seed counts: `configs/` and the chain scripts `scripts/run_v2.sh`,
`run_seeds12.sh`, `run_seed1_hyb.sh` (seed 0 only for aft, its control, a2d and b25; seeds
0-1 for a25; seeds 0-2 for the Task 2b blind/oracle networks and the uncertainty head).
