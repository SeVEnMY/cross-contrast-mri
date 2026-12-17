# Where the paper's numbers come from

For every table, figure and quoted number in `paper/main.tex`: the file it is read from,
the script that wrote that file, and where the underlying per-item outputs are kept.
"Volume" means the RunPod network volume `ccmri-v2-archive`, `/ccmri_v2/` (archive list
and hashes in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md#archives-on-the-runpod-network-volume)).
`runs/` paths are relative to the project root on the pods and are inside those archives.

**Automatic check.** `python scripts/check_paper_numbers.py` reads `main.tex` and the files
below and compares 626 numbers (all of Tables I-III, V-VII and almost all in-text numbers);
the latest report is `results/paper_number_check.txt`. The text tables in `results/v2/`
print three decimals; where such a value ends in 5, the rounding to two decimals is a tie,
and the script decides it with the full-precision value from `results/v2/raw/` (evaluation
JSONs copied from the archives, see its README). After the fixes of 2026-12-10, 12-13 and
12-15 (items 1-9 below) all agree. Run it again after every edit of the paper.

## Open items before submission

Fixed on 2026-12-10 (in the repo and on Overleaf; the paper still fits 10 pages):

1. Table VII, "Offset 1.5 slices", last column: $+0.84$ -> $+0.83$, the bootstrap mean
   computed before rounding as the Methods state (`hybrid_gate2.txt`, block "test
   primary-oracle_true"); $+0.84$ had come from subtracting the rounded entries.
2. Robustness, registration residual: the numbers come from `finetune_regres.py`'s built-in
   evaluation on the first 20 validation subjects (`--eval-subjects 20`), not the test
   split; the sentence now says "(validation, 20 subjects)".
3. Robustness, seeds: "the blind network's PSNR varies by at most 0.04 dB" -> "the SD of the
   blind network's PSNR is at most 0.04 dB" (largest SD 0.043, severe bias; the max-min
   range reaches 0.08 dB).
4. Robustness, Restormer: "(0.505)" -> "(0.505--0.508)", the test guess accuracy at 1 / 2 / 3
   slices.

5. **Table I (corruption RMSE), re-measured on data v2:** the old values were from the
   corruption calibration on data-v1 validation slices (2026-12-01, printout not archived).
   `scripts/calibrate_corruptions.py` was run on all 58 v2 validation subjects (870 slices,
   3 draws each; `results/v2/corruption_rmse_val58.txt`) and, for comparison, on the 6
   subjects of the calibration protocol (`corruption_rmse_val6.txt`). Table I now gives the
   58-subject values to three decimals (two decimals would tie at 0.205): Rician
   0.117/0.232/0.346, bias 0.068/0.136/0.205, ghosting 0.048/0.096/0.144, motion
   0.100/0.205/0.307 (old: 0.12/0.23/0.35, 0.07/0.13/0.20, 0.04/0.09/0.13, 0.10/0.20/0.30).
   All four families stay linear in severity (mild/severe 0.33-0.34); the motion warp
   refitted on v2 equals the configured one to within 0.005, so `MOTION_WARP` is kept. The
   caption now names the sample.
6. **Rounding ties (20 table cells, 5 numbers in the text):** values that the text tables
   print as x.xx5 had been rounded up; the full-precision values put these 25 below the tie:
   Table III Rician blind 31.32 -> 31.31, Ghosting oracle - blind -0.02 -> -0.01; Table VI
   (gating) Clean always 32.32 -> 32.31, Misalign 1 gate - always -0.47 -> -0.48, Misalign 3
   gate 29.33 -> 29.32, Rician blind 31.32 -> 31.31; Table V Clean TTA half-width .38 -> .37,
   Rician b half-width .39 -> .38, Rician TTA half-width .43 -> .42, Motion b NLL -.25 ->
   -.24, Bias b NLL -.31 -> -.30; Table VII Clean ungated 31.99 -> 31.98, Misalign 1 gated MI
   30.43 -> 30.42, ungated 32.00 -> 31.99, LOSO gate 31.27 -> 31.26, Offset 0.5 blind 31.15 ->
   31.14, gated MI 31.13 -> 31.12, Offset 1.5 gated MI 30.42 -> 30.41, Rician severe blind
   31.32 -> 31.31, mean LOSO gate 31.56 -> 31.55; text: moderate Rician oracle - blind +0.05
   -> +0.04, ungated hybrid "32.00 / 32.00 / 32.30" -> "31.99 / 32.00 / 32.30", "31.56 for
   the LOSO-gated hybrid" -> 31.55, guess accuracy under bias 55% -> 54%, Restormer gate
   recovery "57 / 96 / 96%" -> "57 / 95 / 96%". No conclusion changes.
7. **Inferred network:** "equals the blind network everywhere" -> "stays within 0.10 dB of
   the blind network (0.01 dB under misalignment)": under severe motion it is 0.10 dB above
   the blind network, as Table III shows.

8. **The two v1 comparisons rewritten from archived data (2026-12-13).** Both rested on v1
   runs that were not archived. Data section: "At equal training length, the PSNR of every
   target rose by about 2.1-2.3 dB" -> a25 trained for the same 20 epochs "gained 2.2-2.6 dB
   of clean-input validation PSNR on every target" (v1 `results/v1_archive/
   train_ctx3_anchor_epochs.log` vs v2 `results/v2/raw/pod2_v2/runs/
   nafnet32_ctx3_anchor_seed0/train.log`, epoch 20: T1 +2.23, T2 +2.63, PD +2.38; on the
   training mixture +2.13 / +2.37 / +2.14). Discussion: the v1 test numbers (AUROC 0.70 /
   0.87 / 0.94; gating 26 / 62 / 73%) -> the archived validation numbers, "gating recovered
   19%, 63% and 73% of the oracle's gain, against 52%, 93% and 96% on v2" (v1 AUROC was
   never archived, so it is dropped). Same 58 validation subjects in both versions
   (`splits/` unchanged since 6abf064). Still 10 pages.

9. **Told slab thickness, re-run on v2 (2026-12-15).** The v1 result "a network told the slab
   thickness was no better (within 0.05 dB; first data version)" had no archived source.
   Re-run on v2: `finetune_regres.py --init oracle --seed 0` (the blind run's recipe, 9020
   steps, 20 validation subjects), GPU pod `ccmri-regresmeta`; result in
   `results/v2/raw/regresmeta_v2/` (archive `regresmeta_v2.tar`). Told minus blind
   fine-tune: +0.04 to +0.14 dB in-plane and through-plane up to 3 voxels, +0.30 dB
   through-plane at 5 voxels, against +0.09 dB on clean inputs (the two networks start from
   different Task 2b networks); the blind fine-tunes of seeds 0-2 differ by an SD of at most
   0.035 dB. So on v2 the information is worth a little at thick through-plane slabs and about
   the clean-input offset elsewhere: Table IV "none (within 0.05 dB; first data version)" ->
   "small: <=0.30 dB (val.)"; Robustness sentence rewritten with these numbers. Still 10 pages.

10. **Submission front matter (2026-12-17).** First-page footnote: sole author, independent
   researcher, zj2028@nyu.edu, code link to this repository (made public). Draft note
   removed; `\nrf` prints nothing. 33 of the 35 daggered citations were read in full
   (`docs/CITATION_READS.md`); studholme1999 and efron1993 could not be obtained and stay
   cited as checked against their records only. Still 10 pages.

Every number in the paper now has a source file in the repo.

## Tables

Numbering follows the order of the floats in `main.tex`.

| Table | Content | Source in the repo | Written by | Per-item / raw |
| --- | --- | --- | --- | --- |
| I `tab:corruptions` | Corruption families, source RMSE per level | `results/v2/corruption_rmse_val58.txt` (58 val subjects; 6-subject protocol: `corruption_rmse_val6.txt`) | `scripts/calibrate_corruptions.py --split val` (ccmri-rmse pod, 2026-12-10) | the run is deterministic given the seed; no per-item file |
| II `tab:census` | Through-plane offset v1 vs v2 | `results/data_qc/t1_offset_census_v1_unbiased.txt`, `t1_offset_census_v2.txt` | `scripts/t1_offset_census.py` | `splits/` QC records |
| III `tab:grid` | Task 2b grid: blind / oracle / inferred, test; oracle - blind on val in brackets | blind and oracle: `results/v2/diag_ctx_test.txt` (columns `blind`, `oracle_`); val brackets: `diag_ctx_val.txt`. Dropped-source row and Inferred column: `results/v2/raw/pod2_v2/runs/nafnet32_task2b_*_seed0/eval_task2_test_head_fov.json` (`psnr_avg`) | `eval_task2.py` -> `runs/nafnet32_task2b_{blind,oracle,inferred}_seed0/eval_task2_test.json`; `eval_ctx.py` + `scripts/diag_ctx.py` | `pod2_v2.tar` |
| IV `tab:identharm` | When does reliability help | severe/moderate: `diag_ctx_test.txt`; motion over 3 seeds: `v2_s0_test_tables.txt` (gating_test_s0) + `gating_test_seed{1,2}.json`; mild level: `results/v2/raw/` (eval_task2 JSONs); registration residual (validation): `results/v2/raw/{pod2_v2,regresmeta_v2}/runs/nafnet32_regresft_*_seed0/eval_regres_ft.json` (item 9) | as above | `pod2_v2.tar`, `pod1_v2.tar` |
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
comment line for rotation and translation). "2.2-2.6 dB of clean-input validation PSNR"
(a25, 20 epochs, v1 vs v2): last `epoch 19 done` line of
`results/v1_archive/train_ctx3_anchor_epochs.log` and of
`results/v2/raw/pod2_v2/runs/nafnet32_ctx3_anchor_seed0/train.log` (item 8).

**Methods.** tau = 0.256: `v2_s0_test_tables.txt` (gating_test_s0, "tau = 0.2560 (from
runs/gating_val.json)"). lambda = 0.222, delta = 0.0043: `hybrid_gate2.txt` ("primary").

**Results, clean inputs.** Task 1 (33.36, 32.925 +- 0.001, 32.649 +- 0.017; head mask 32.47 /
32.12 / 31.83): `results/v2/task1_v2_summary.txt` (split=test, mask=head_fov and head) and
`results/v2/v2_restormer_task1.txt`.

**Results, when does side information help.** 3.3-6.9 dB loss, 28.85 (dropped), oracle gains
1.29 / 2.93 / 3.94 and the moderate-level gains: `diag_ctx_test.txt` (28.85 and the
inferred network within 0.10 dB: `results/v2/raw/pod2_v2/runs/nafnet32_task2b_*_seed0/
eval_task2_test_head_fov.json`, Table III). Mild level "within 0.06 dB": the same JSONs.
Counterfactual reliability (30.47 / 29.80 / 29.50; 30.34 / 29.80 / 29.34; 29.47 / 28.90 /
28.93; 29.21 / 27.12 / 26.03; 26.93 / 23.08 / 21.30; 90 / 100 / 96%; 2.3-4.7 dB):
`results/v2/raw/pod2_v2/runs/nafnet32_task2b_oracle_seed0/eval_rcf_test_head_fov.json`
(`eval_r_counterfactual.py --split test`).

**Results, detect and quantify.** AUROC (0.866 / 0.975 / 0.993, 1.000, 0.928; pooled 0.814 /
0.641 / 0.594), Spearman (0.906 / 0.831 / 0.319), pixel correlation (0.45-0.50, about 0.30):
`v2_s0_test_tables.txt`, `unc_test_s0` blocks DETECTION and LOCALISATION. Coverage
(0.874-0.932; TTA 0.831 / 0.778 / 0.744) and NLL: `calib_all_s0` TEST block. Ovadia and
Gustafsson numbers: the cited papers.

**Results, resolve.** Alarm rates (8.2%, 46.8 / 91.3 / 99.3%, 69%), recovered shares (53 / 94 /
96%, 90 / 100 / 96%, -2 / 8 / 15%), guess accuracy (50.4 / 50.5 / 50.7%; 95 / 66 / 54 / 68%):
`v2_s0_test_tables.txt`, `gating_test_s0`. Gate vs blind (0.01-0.10, -0.70): `diag_ctx_test.txt`.
Designation cost (0.10, 0.40, 0.35 dB, validation) and wrong vs right flag at 3 slices on
validation (21.56 vs 29.22 dB): `results/v2/raw/pod2_v2/runs/designation_val.json`
(`eval_designation.py --split val`; `by_target_and_flagged_contrast` at r=0.4, and
`misalign3` `flag_other@0.4` / `flag_k@0.4`). (`gating_val.json`, named here before, gives
21.61 / 29.02 under the gating policy's anchor, not these numbers.) The test values under
the gating policy (21.58 vs 29.34) are in `gating_test_s0`.

**Results, correct.** 2D anchor (+0.96 / +2.50 / +3.32, 74 / 85 / 84%, control +0.03 / +0.01 /
+0.01, 0.03-0.14): `v2_s0_test_tables.txt`, `anchor_test` ("anchor_net-blind", per-condition
lines). MI re-selection (31.55 / 31.56 / 31.99, 1.1-2.5 dB, 82 / 91 / 57%, 0.9 and 0.8-1.2 dB,
gated MI vs a25): `diag_ctx_test.txt` (PSNR table, "MI diagnosis", "gated MI"). 2.5D context
(12 of 15, +0.09 / +0.19 / +0.00 [-0.02, +0.02], -0.07, a2d +0.06 to +0.32, b25 - blind +0.05
to +0.21, a25 - b25): `diag_ctx_test.txt` ("diff mean[lo,hi]" rows). Hybrid and confidence gate
(31.99 / 32.00 / 32.30, -0.61, -0.56 to -1.10, 18%, +0.18 to +0.69, 69%, 71-74%):
`hybrid_test.txt` (PSNR table and blocks "hyb-a25", "hyb-mi_blind"); (+0.73 / +1.87 / +2.73,
+0.71 / +1.38, -0.13, -0.91, 54 / 92 / 97%, 0.9%, 1.4-8.1%, +0.82 / +2.06 / +2.73, -0.13 to
+0.16, +0.18 to +1.12, 31.65 / 31.55 / 31.35 / 31.20, 31.64 / 31.56, within 0.05):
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
`train.log` (`results/v2/raw/{seed1hyb,pod2_v2}/runs/nafnet32_ctx3_anchor_seed*/train.log`). Restormer (33.18 / 33.27, +1.55 / +3.43
/ +4.55, 29.59 / 27.13 / 25.75, 0.246, 7.3% and 49 / 94 / 99.8%, 0.505-0.508, 57 / 95 / 96%, -1 / 10 /
17%): `results/v2/v2_restormer_gating.txt`, test section. Registration residual:
`results/v2/raw/pod2_v2/runs/nafnet32_regresft_blind_seed0/eval_regres_ft.json` (20
validation subjects, item 2); the told-thickness network (0.30 / 0.04-0.14 / +0.09 dB):
`results/v2/raw/regresmeta_v2/runs/nafnet32_regresft_meta_seed0/eval_regres_ft.json`, minus
the blind run (item 9).

**Discussion.** v1 comparison on validation (gating recovers 19 / 63 / 73% on v1 against
52 / 93 / 96% on v2): `results/v1_archive/gating_val.json` and
`results/v2/raw/pod2_v2/runs/gating_val.json` (`recovered.gate_anchor_known`). The earlier
v1 test numbers (AUROC 0.70 / 0.87 / 0.94; gating 26 / 62 / 73%) were removed: their runs
stayed on pods 1-2 under `runs_v1/` and were not archived (item 8).

**Limitations.** Seed counts: `configs/` and the chain scripts `scripts/run_v2.sh`,
`run_seeds12.sh`, `run_seed1_hyb.sh` (seed 0 only for aft, its control, a2d and b25; seeds
0-1 for a25; seeds 0-2 for the Task 2b blind/oracle networks and the uncertainty head).
