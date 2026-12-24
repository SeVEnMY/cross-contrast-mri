# Experiment log

What was run for the paper (`paper/main.tex`, "Cross-Contrast MRI Synthesis When One
Source Contrast Is Corrupted"), in order, with the code, the runs, the machines and where
the outputs are kept. Dates are US Eastern time (commit timestamps). Which file each number
in the paper comes from is in [`PAPER_DATA.md`](PAPER_DATA.md); the training recipe and
metric conventions are in [`../TRAINING.md`](../TRAINING.md).

Conventions that hold throughout:

- Splits are by subject: 403 train / 58 val / 116 test (`splits/`), stratified by site.
- Every network sees the same seeded corruption draws (`EVAL_SEED`; per item
  `default_rng([EVAL_SEED, i, target])`), so all policies are compared on identical items.
  Each test condition has 31,149 items (10,383 slices x 3 targets); all are valid.
- PSNR uses data range 8 in z-score units, inside the target foreground restricted to the
  field of view common to all three contrasts (`data.metric_mask`, "head_fov").
- Thresholds, identification rules and calibration factors are fitted on val only; test is
  used only for reporting. Differences carry 95% subject-cluster bootstrap CIs (2,000
  resamples).
- Unless stated, results are seed 0 on data v2.

## 1. Data and preprocessing (2026-11-30 to 12-01)

- IXI T1/T2/PD archives re-downloaded and checked byte-identical to the TorchIO reference
  MD5s (`notes/caveats-and-limitations.md`, item A1). 581 subjects with T1, 577 with all
  three contrasts, 0 excluded by QC.
- `prep_slices.py` (data v1): T2 and PD registered to T1 by separate affine transforms with
  an NMI do-no-harm guard; sagittal slices (middle 60%), 256 x 256, z-scored per volume.
- Corruptions (`corruptions.py`): Rician noise, bias field, ghosting, in-plane motion, at
  severity s in (0, 1]; reporting levels mild / moderate / severe = 1/3, 2/3, 1. The motion
  severity is warped so that source RMSE grows linearly in s
  (`scripts/calibrate_corruptions.py`, fitted on 90 v1 val slices, commit 36a9be3).
- Metric mask: `scripts/diag_fov.py` showed that T2/PD image a smaller slab than T1, so
  Task 2 metrics use the common field of view (commit 36a9be3).

## 2. Task 1 baselines on data v1 (12-01)

U-Net, NAFNet-32 (seeds 0-2) and Restormer (seed 0) with `train.py` and `configs/*_task1_*`
(`scripts/run_week1.sh`, `scripts/run_overnight1.sh`; logs in `results/chain-logs/`,
per-run metrics in `results/<run>/`). Superseded by the v2 reruns in section 8; the v1
records are in `results/RESULTS.md`. A SynDiff reproduction was started and is not in the
paper.

## 3. Task 2 and Task 2b networks (12-01 to 12-02)

- `train_task2.py`, `models.py`, `reliability.py`: NAFNet-32 with the two sources, a 3-channel target
  code and, in conditioned variants, two reliability maps. Modes: blind, oracle (true r),
  inferred (r from a small head trained with BCE on logits, detached).
- Mix per sample: 20% clean, 15% one source dropped, 65% one source corrupted.
- Task 2b (commit e1a8bd4) adds through-plane misalignment (the source replaced by the same
  contrast 1-3 slices away) as a fifth, non-identifiable family; fractional offsets 0.5 /
  1.5 / 2.5 are evaluation-only.
- Severity grid: `eval_task2.py` -> `runs/<run>/eval_task2_<split>.json`.
- Runs: `nafnet32_task2b_{blind,oracle,inferred}_seed0` (configs in `configs/`).

## 4. Probes on top of the Task 2b networks (12-03)

| Probe | Script | Output (`runs/`) |
| --- | --- | --- |
| Counterfactual reliability (true / constant 0.4 / withheld / swapped / noisy r) | `eval_r_counterfactual.py` | `<oracle run>/eval_rcf_<split>_head_fov.json` |
| Registration residual (slab + interpolation; through- and in-plane) | `finetune_regres.py` | `nafnet32_regresft_blind_seed0/` |
| Laplace scale head on the blind network (mean detached) | `finetune_uncertainty.py` | `nafnet32_unc_blind_seed0/` |
| Detection (AUROC), error ranking, localisation, calibration (b, LOSO, flip TTA) | `eval_uncertainty_full.py` | `<unc run>/eval_uncertainty_full_<split>.json` |
| Interval calibration on equal terms (fit on clean val) | `calib_analysis.py` | `<unc run>/calib_analysis.json` |
| LOSO gating, anchor known vs guessed, wrong-anchor cost | `eval_gating.py` | `gating_<split>.json` (tau = 95th pct of clean val LOSO) |
| Cost of flagging a clean source, by contrast pair (val) | `eval_designation.py` | `designation_val.json` |

The finalisation chain (`scripts/run_finalize_seed0.sh`, commit 8b4b46f) runs the val fits
first, then the test evaluations with the val-fitted thresholds.

## 5. Seeds 1-2 and Restormer configs (12-04)

`scripts/run_seeds12.sh`: Task 2b blind and oracle networks, uncertainty head and headline
evaluations (gating val/test) for seeds 1 and 2. Restormer Task 2b blind/oracle configs
(`configs/restormer_task2b_*`).

## 6. Anchor-conditioned networks (12-04)

- 2D anchor fine-tune (`finetune_anchor.py`): the oracle network fine-tuned with a one-hot
  anchor code in place of reliability maps (`nafnet32_anchorft_seed0`, "aft"), and the
  identical fine-tune without the code (`nafnet32_anchorft_ctrl_seed0`). Paired evaluation:
  `eval_anchor.py` -> `anchor_<split>_ft.json` (`scripts/run_anchor_ft.sh`).
- 2.5D context (`train_ctx.py`, `context.py`, `eval_ctx.py`; commit 90293af): 7 slices per
  source, centre channels identical to the 2D inputs (`scripts/check_ctx.py` checks this).
  Runs `nafnet32_ctx3_anchor_seed0` (a25), `nafnet32_ctx3_blind_seed0` (b25),
  `nafnet32_ctx0_anchor_seed0` (a2d, 2D anchor from scratch).
- MI slice re-selection baseline in `eval_ctx.py` (commit e58f66c): given the anchor, pick
  the other source's slice within +-3 by NMI (32-bin joint histogram) and feed the pair to
  the 2D blind network; gated MI = the same on a LOSO alarm.
- Summary tables: `scripts/diag_ctx.py` -> `results/v2/diag_ctx_{val,test}.txt`.

## 7. Through-plane offset census and data v2 (12-04 22:00 to 12-05)

- `scripts/t1_offset_census.py`: per subject, the through-plane offset between contrasts as
  the vertex of a parabola through the NMI at the best integer shift and its neighbours.
  The first census used an interpolated fractional search that is biased towards +-0.5
  slice (`scripts/diag/zshift_bias.py`); the unbiased re-measurement of v1 is
  `results/data_qc/t1_offset_census_v1_unbiased.txt`.
- Finding: header-aligned PD/T2 sat a median 0.32-0.39 slice off T1 at Guys and HH, and the
  subjects whose separate affine registrations had been kept were off by more than a slice
  in 48-100% of cases.
- `prep_slices_v2.py` (data v2): one rigid Euler3D PD->T1 transform (Mattes MI,
  multi-resolution, T1 mask) applied to both PD and T2; guard |residual| <= 0.3 slice.
  Rigid chosen for all 577 subjects; residual T1->PD median -0.01 slice (SD 0.07)
  (`results/data_qc/t1_offset_census_v2.txt`).
- v1 validation results archived in `results/v1_archive/` before the retrain.

## 8. Data v2 retrain of everything in the paper (12-05 to 12-07)

`scripts/run_v2.sh` with one lane per chain, the v1 recipes, seeds and val-only fitting
unchanged, on three RunPod GPU pods (pods 1-3; the Restormer Task 1 run on an RTX PRO
6000):

| Lane | Contents | Archive |
| --- | --- | --- |
| `s0` | Task 2b blind/oracle/inferred seed 0; gating val (tau); anchor fine-tune + control; regres and uncertainty fine-tunes; all seed-0 val then test evaluations | `pod2_v2.tar` |
| `ctx` | a25, b25, a2d; `eval_ctx` val/test | `pod2_v2.tar` |
| `seeds` | seeds 1-2 (`run_seeds12.sh`) | `pod1_v2.tar` |
| `task1` | U-Net and NAFNet-32 Task 1, seeds 0-2; clean scores (head, head_fov) | `pod1_v2.tar` |
| `restormer_t1` | Restormer Task 1 seed 0 | `pod2_v2.tar` |
| `restormer2b` | Restormer Task 2b blind + oracle seed 0; gating val/test | `pod3_v2.tar` |

Each pod's `runs/` was packed by `scripts/archive_runs.py` (best.pt without optimizer
state, logs, eval JSONs, MANIFEST). Result text committed to `results/v2/` in commits
ecf5627, 4de14d2, e0b141b, 26551f3, 37c4a68, 8294033.

## 9. Hybrid: MI re-selection fed to a25 (12-07 to 12-08)

- `eval_ctx.py --runs nafnet32_ctx3_anchor_seed0:a25 --hybrid a25 --tag _hyb` (commit
  6e5b199): the other source's 7-slice window re-centred on the MI pick, passed with the
  anchor's window and code to a25, no retraining; also the LOSO-gated hybrid and gated MI.
  The dataset window was widened to +-6; `scripts/check_hybrid.py` verified that the central
  7 slices and every earlier number reproduce bit for bit.
- Variant chosen on val by a rule fixed in advance (gated hybrid wins 10/15 conditions).
- GPU pod `ccmri-hybrid` (RTX PRO 4500 SE, $0.73/h): val 5.45 h, test 10.9 h; about $17.8
  in all. Summaries `results/v2/hybrid_{val,test}.txt` (d24c7e5, f86e1da); per-item JSON/NPZ
  in `hyb_v2.tar`.

## 10. Confidence gate (12-08)

- `scripts/mi_margin.py --split {val,test}`: per-item NMI of every candidate slice, both
  anchors (CPU only), rebuilding exactly the items of the hybrid run.
- `scripts/fit_reselect_gate.py`: gate G(lambda, delta) re-selects iff LOSO > lambda and the
  MI margin NMI(pick) - NMI(centre) >= delta; grid 51 x 50; chosen on val by the highest
  equal-weight mean PSNR over 15 conditions: lambda = 0.2219, delta = 0.00425. Checks: MI
  pick agreement >= 0.9999 with the GPU run; recomputed a25 / hybrid / LOSO-gated hybrid
  means equal the run's JSON exactly.
- 16 vCPU CPU pod ($0.64/h), about 50 min, about $0.55. Results
  `results/v2/hybrid_gate2.{txt,json}` (c864b40); per-item MI scores in `gate2_v2.tar`.

## 11. Second seed for the correction (12-08 to 12-09)

`scripts/run_seed1_hyb.sh`: a25 retrained with seed 1 (`configs/nafnet32_ctx3_anchor_seed1.yaml`,
5.3 h), hybrid val (4.75 h) and test (9.5 h) with the seed-1 blind and oracle networks and
the seed-1 LOSO threshold, MI margins reused from seed 0 (same items), gate refitted on val
(lambda = 0.2265, delta = 0.00425) and seed 0's thresholds applied as a check
(`--fixed`). `scripts/finalize_seed1.sh` archived and verified. GPU pod `ccmri-seed1` (RTX PRO
4500, $0.73/h), about $15. Result `results/v2/hybrid_gate2_seed1.txt` (ecf4e6f); run
directory, JSON/NPZ and logs in `seed1hyb_v2.tar`.

## 12. Paper (12-08 to 12-10)

- First draft in the official TMI template (`paper/`, ceca677); revised after an internal
  review (02492a7); seed 1 added (ecf4e6f).
- Qualitative figures (e9ff5c7, f41326c): `scripts/dump_examples.py` re-ran the seed-0
  blind, oracle and a25 networks on CPU for one test item chosen by a rule fixed before any
  image was viewed (IXI055, sagittal slice 58/90, PD target, T1 affected); stored PSNRs are
  used, CPU recomputation differs by <= 0.019 dB. 16 vCPU CPU pod, about 20 min, about
  $0.2; outputs in `examples_v2.tar.xz`, metadata in `results/v2/examples/examples.json`.
- Figure drawing code: `paper/figures/src/` (copied from the compute notebook).
- Fit to the TMI 10-page limit (34e915c); official `IEEEtran.bst` v1.14 (a561fe3); new title
  (67fab94); text-overlap check against 22 cited full texts, 0 runs of >= 8 words
  (`scripts/simcheck.py`, `results/simcheck/`, f9ac36c); Acknowledgment disclosing AI use
  (47bd6b1). The same `main.tex` is on Overleaf.
- `scripts/check_paper_numbers.py` checks the numbers of `main.tex` against `results/`
  (report: `results/paper_number_check.txt`). It found four small errors, fixed the same
  day in the repo and on Overleaf (`PAPER_DATA.md`, items 1-4).

## 13. Corruption RMSE on data v2; raw run files (12-10)

- CPU pod `ccmri-rmse` (2 vCPU, 8 GB, $0.08/h, EU-RO-1, volume attached), about 25 min,
  about $0.04; terminated after the outputs were copied and their hashes checked.
- `scripts/calibrate_corruptions.py` on the v2 validation slices: all 58 subjects (870
  slices, 3 draws; `results/v2/corruption_rmse_val58.txt`) and the 6 subjects of the
  calibration protocol (`corruption_rmse_val6.txt`). Mild/severe RMSE is 0.33-0.34 for all
  four families with the configured motion warp; the warp refitted on v2 differs from the
  configured one by at most 0.005, so it is kept. Table I now has the 58-subject values.
  The `corruptions.py` inside `hyb_v2.tar`'s code bundle has the same code as the repo's
  (AST equal; only comments differ).
- Evaluation JSONs and the two a25 `train.log` files were copied from `pod1_v2.tar`,
  `pod2_v2.tar`, `pod3_v2.tar` and `seed1hyb_v2.tar` into `results/v2/raw/` (1.5 MB; every
  file matches its archive manifest). The check script now covers the numbers that had a
  source only on the volume, and uses the full-precision values to break rounding ties of
  the three-decimal text tables. That found 25 numbers (20 table cells, 5 in the text) rounded
  the wrong way at the second decimal and one overstatement about the inferred network (`PAPER_DATA.md`, items 5-7);
  all fixed in the repo and on Overleaf (still 10 pages). 611 numbers, 0 mismatches.
- 12-13: the last two numbers without an archived source (the v1-vs-v2 PSNR gain and the v1
  numbers in the Discussion) were rewritten from archived files: the a25 epoch logs of v1 and
  v2, and the v1 and v2 `gating_val.json` (`PAPER_DATA.md`, item 8). 620 numbers, 0
  mismatches. One v1 result remains without an archived source: the told-slab-thickness
  comparison for registration residual (labelled as v1 in the paper).

## 14. Told slab thickness on data v2 (12-15)

- The last v1-only result (a network told the slab thickness is no better on registration
  residual) re-run on v2: `finetune_regres.py --init oracle --seed 0 --run-name
  nafnet32_regresft_meta_seed0`, same recipe as `nafnet32_regresft_blind_seed0` (4 epochs,
  9020 steps, lr 5e-5; 20 validation subjects, each residual condition with the true
  reliability and with r = 1).
- Code: the `code.txz` bundle in `hyb_v2.tar`, whose nine files used here have the same syntax
  trees as the repo's (docstrings and comments aside); `splits/train.txt` copied from the
  repo; inputs checked against the archive hashes (oracle checkpoint 74f1a216...).
- GPU pod `ccmri-regresmeta` (RTX PRO 4500, $0.73/h, EU-RO-1, volume attached), 18:31-19:47
  ET, about $0.90. Training 47.7 min, evaluation 17 min. Archived as `regresmeta_v2.tar` on the
  volume (entry added to `SHA256SUMS` and `README.txt`); eval JSON, train.log and run log in
  `results/v2/raw/regresmeta_v2/`. Pod terminated after the copy was verified.
- Result (told minus blind fine-tune): +0.04 to +0.14 dB in-plane and through-plane up to 3
  voxels, +0.30 dB through-plane at 5 voxels, +0.09 dB on clean inputs; blind seeds 0-2 SD
  <= 0.035 dB. Paper updated (`PAPER_DATA.md`, item 9). 626 numbers, 0 mismatches, every one
  with a source in the repo.

## 15. Edge check for a possible follow-up paper (12-16)

Two cheap checks of an idea for a second paper (edge-aware training or edge-based corruption
detection). Validation split only (58 subjects); nothing in the paper changed.

- **Check 1, edge agreement as a corruption detector.** Scores computed on the two sources
  alone, inside the source-derived mask: `ngf` = 1 - mean squared cosine of the two
  sources' gradient directions; `gmc` = 1 - correlation of gradient magnitudes; `_s1`
  smooths with a Gaussian (sigma 1) first; `lap_max` is a single-source baseline (larger of
  the two sources' mean |Laplacian|). 3000 evenly spaced items per condition, the same
  conditions and corruption code as `eval_uncertainty_full.py`. AUROC clean vs condition,
  compared with the LOSO / b / TTA AUROCs already in
  `results/v2/raw/pod2_v2/runs/nafnet32_unc_blind_seed0/eval_uncertainty_full_val.json`.
- **Check 2, where the error sits.** Edge band = top 10% Sobel magnitude of the clean target
  inside `head_fov`. Blind (`nafnet32_task2b_blind_seed0`) and a25
  (`nafnet32_ctx3_anchor_seed0`, anchor = the clean source) on 150 evenly spaced items per
  condition (W = 3 context, same items in every condition): share of squared error in the
  band, PSNR in band / rest / all (peak 64), and the band's share of the excess error over
  clean.
- Code: `scripts/edge_check.py` (run with `--n1 3000 --n2 150`, threads 2) on top of the
  `code.txz` bundle in `hyb_v2.tar`, whose nine modules used here have the same syntax trees
  as the repo's. Checkpoint hashes matched the archive manifest (a25 a0588c48..., blind
  cdda367e...). Summary: `scripts/edge_check_summary.py` -> `results/v2/edge_check_val.txt`.
- CPU pod `ccmri-edge` (2 vCPU, 8 GB, $0.08/h, EU-RO-1, volume attached), about 10:14-10:58
  ET, about $0.07. Check 1 took 558 s, check 2 1312 s. Results
  copied off and checked (numeric leaf count and weighted sum of both JSON files match the
  pod's), scratch folder `/workspace/edge_tmp` deleted, pod terminated.
- Result, check 1: edge agreement is a weaker detector than LOSO on every non-drop condition
  (pooled 0.670 for `ngf_s0` vs 0.822 for LOSO; misalignment 0.67/0.83/0.93 vs
  0.88/0.98/1.00); bias field is invisible to it (0.51). Rician noise is caught perfectly by
  the single-source `lap_max` (1.000), so it needs no cross-contrast cue at all.
- Result, check 2: on clean inputs about 28% of the squared error sits in the 10% edge band
  (band PSNR about 5.4 dB below the rest, both models). Corruption does not move the excess
  error towards edges (excess share 0.19-0.26, at or below the clean share). Edges are a
  general weakness of the synthesis, not a corruption-specific one.
- Files: `results/v2/edge_check/edge_check1_val.json`, `edge_check2_val.json`,
  `edge_run.log`; `results/v2/edge_check_val.txt`.

## 16. Learned slice matcher pilot (12-16)

First check of a follow-up idea: replace the hybrid's NMI slice search (and its gate) with a
learned cross-contrast slice matcher (LSM). Validation split only; nothing selected on it;
the paper is unchanged. Plan, criteria and design fixed before the run.

- Model (`slice_match.py`): pairwise scorer. Input: the anchor's centre slice and one
  candidate slice of the other source (avg-pooled to 128 x 128), plus a one-hot of the
  ordered contrast pair (6 kinds); 5 conv stages (stride 2), global pool, MLP -> one score;
  softmax over the 7 candidates (offsets -3..3), cross-entropy on the true offset (-shift;
  0 when the other source is not misaligned; dropped other source left out). 0.76 M params.
- Training: `context.ContextTrainDataset` sampling (W = 3, the a25 stream) with misalignment
  4 times as likely among the corrupted items (`--misalign-weight 4`); 403 train subjects,
  6000 steps, batch 32, AdamW 1e-3, cosine, last checkpoint (11.4 min with loading). Running
  training accuracy ended at 0.98-0.99; the loss spiked in the second half (a few
  over-confident ties), accuracy did not.
- Evaluation (`scripts/eval_lsm.py`): the 15 validation conditions of the hybrid evaluation,
  same items and windows (`ContextEvalDataset`, context 6, seed_context 3; k, shift, target
  of every item asserted equal to the stored run). For each anchor the LSM picks an offset,
  `eval_ctx.hybrid_input` re-centres the other source's window, the frozen a25 reads it. No
  gate. a25, ungated MI hybrid and the stricter gate (primary) come per item from the stored
  `ctx_val_hyb.npz` / `mi_margin_val.npz` through `fit_reselect_gate.load` / `policy`
  (gate2-archive version of that script; `policy` identical to the repo's). Stored means
  reproduced exactly (a25 31.116, hyb 31.251, primary 31.582).
- Pod `ccmri-lsm` (RTX PRO 4000 24 GB, 10 vCPU / 31 GB in the container, $0.57/h + disk,
  EU-RO-1, volume attached), 11:29-15:36 ET 12-16, about $2.37.
  Setup, smoke test (20 steps, 2 conditions) and training took 25 min, evaluation 92 min
  (about 6 min per condition, GPU-bound); the pod then sat idle about 2 h before it was
  terminated (the wrap-up check-in fired but the session paused after copying the results).
  Archive hashes checked; code bundle from `hyb_v2.tar` matched the repo by AST hash (all 13
  modules used; Python 3.12); a25 `best.pt` sha a0588c48500f23a5 as in the manifest.
- Result (`results/v2/lsm_val.txt`): all three criteria pass.
  (a) Pick accuracy LSM vs MI: clean 0.986 vs 0.817; misalign 1/2/3 0.986/0.986/0.999 vs
  0.817/0.817/0.912; artifacts 0.95-0.99 vs 0.71-0.81; fractional 0.99-1.00 vs 0.96-0.98.
  (b) Equal-weight mean over the 15 conditions: LSM 31.805, primary 31.582, MI hybrid
  31.251, a25 31.116. LSM - primary: misalign 1/2/3 +1.32/+0.76/+0.37, f15/f25
  +0.35/+0.12, artifacts +0.02 to +0.08, clean +0.00 (n.s.). LSM - MI hybrid +0.04 to
  +1.12 everywhere. LSM on misalign 1/2/3 (32.52-32.53) equals clean a25 (32.53).
  (c) Worst LSM - a25 -0.034 (ghosting/sev); on clean, rician, motion, bias and ghosting
  LSM - a25 is -0.02 to -0.03 dB.
- Where the small negatives come from (corrected 12-16 evening; an earlier version of this
  log blamed GPU numerics, which is wrong). Split each non-misalign condition's items by
  whether the LSM picks offset 0 (input identical to a25's). On those items the mean
  LSM - stored a25 is 0.0000 (|d| <= 0.0001 in all 9 conditions, both anchors; single items
  differ by up to 0.07 dB, but these average out). The whole -0.01 to -0.05 dB comes from the
  1.4-4.9% of items with a non-zero pick, each costing 0.5-1.6 dB (clean, good anchor:
  98.64% pick 0, the rest -1.10 dB on average). So it is the method's few wrong picks on
  aligned inputs, not numerics.
- The misses on clean, misalign 1 and misalign 2 are the same 212 items; 174 of them pick
  offset -3, one per (subject, target), most likely ties among clamped duplicate candidates
  at the stack edge (a pick among identical slices). LSM confidence separates misses from
  hits (mean max softmax 0.31-0.68 vs 0.99). Candidate fix, to be fitted on val only:
  break ties (equal or near-equal scores, or duplicated candidate slices) toward offset 0.
- Files: `slice_match.py`, `scripts/eval_lsm.py`, `scripts/lsm_summary.py`;
  `results/v2/lsm_val.json` (copied off the pod; numeric-leaf count and weighted sum match
  the pod's) and `results/v2/lsm_val.txt`. Checkpoint, logs and per-item NPZ in
  `lsm_v2.tar` on the volume.

### 16b. Test confirmation (12-16)

Same checkpoint (`last.pt` sha 07ebf235a323254a), same code (`slice_match.py`
c05ec0c2b0d18d02, `eval_lsm.py` e7de979c0440e5bc), no change after the val result; the same
three criteria, (b) against test primary on the same items.

- Pod `ccmri-lsm-test` (RTX PRO 4500 Blackwell 32 GB, 62 GB RAM in the container, $0.73/h
  with disk, EU-RO-1, volume attached), about 15:46-18:14 ET 12-16, about $1.8. Setup 4 min (archive hashes, code and checkpoint hashes all checked);
  evaluation 8338 s (15 conditions x about 553 s, 31,149 items each, all valid); backup
  chained after it (`lsm_test_v2.tar`, BACKUP_OK); results copied and the pod terminated
  about 5 min after the eval ended (self-stop 40 min after backup and a cap watchdog were
  set as fallbacks, not needed).
- Result (`results/v2/lsm_test.txt`): all three criteria pass on test.
  (a) Pick accuracy LSM vs MI: clean 0.986 vs 0.821; misalign 1/2/3 0.986/0.986/0.998 vs
  0.821/0.821/0.911; artifacts 0.95-0.99 vs 0.71-0.82; fractional 0.99-1.00 vs 0.96-0.98.
  (b) Equal-weight mean over 15 conditions: LSM 31.876, primary 31.650, MI hybrid 31.345,
  a25 31.204. LSM - primary: misalign 1/2/3 +1.29/+0.73/+0.36, f15/f25 +0.34/+0.13,
  artifacts +0.03 to +0.10, clean +0.01 [+0.00, +0.03]; every CI above 0. LSM - MI hybrid
  +0.05 to +1.07 everywhere. LSM on misalign 1/2/3 (32.58-32.59) is at clean a25 (32.59).
  (c) Worst LSM - a25 -0.037 (ghosting/sev); clean and artifacts -0.01 to -0.04, every CI
  below 0.
- Same split of the small negatives on test: on pick-0 items mean LSM - a25 is 0.0000 in all
  9 non-misalign conditions, both anchors; non-zero picks (good anchor 1.4-5.3%, bad anchor
  1.5-1.9%) cost 0.5-1.1 dB (good) and 1.1-1.8 dB (bad). Clean misses: 451, of which 347
  pick -3 (116 subjects x 3 targets = 348, so again about one stack-edge item per
  (subject, target)), 91 pick -1, 13 pick +1.
- Files: `results/v2/lsm_test.json` (copied off the pod; 320 numeric leaves, weighted sum
  matches the pod's) and `results/v2/lsm_test.txt`. Eval log, per-item NPZ and setup log in
  `lsm_test_v2.tar` on the volume.

### 16c. Tie-break toward offset 0 (12-16)

Fix for the stack-edge misses of 16/16b, computed from the stored per-item results
(`scripts/lsm_tiebreak.py`, CPU only, no new network outputs).

- Rule: per anchor, an LSM pick != 0 becomes offset 0 when pmax - p(offset 0) <= eps. The
  a25 input at offset 0 is the stored a25 input, so a switched item takes the stored a25
  PSNR of that item and anchor (items the LSM already sends to 0 match it on average, 16).
  eps chosen on val from {1e-6, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1} by the
  15-condition mean (ties to the smaller eps); test computed once, after eps was fixed.
  Criteria fixed in the script before the run (test): (1) mean(15) above LSM's; (2) worst
  LSM+TB - a25 closer to 0 than LSM's -0.037; (3) every misalignment condition within
  -0.02 dB of LSM.
- Val grid: the mean is 31.8149 for every eps from 1e-6 to 0.3 (31.7473 at 0.5, 31.1155 at 1,
  which is a25), so every switch is an exact tie in the stored probabilities (1.1-2.3% of
  items in the non-misaligned conditions, the stack-edge items of 16). Chosen eps 1e-6: no
  fitting in effect.
- Test (`results/v2/lsm_tb.txt`): all three criteria pass. Mean(15) LSM 31.876 -> LSM+TB
  31.886 (primary 31.650, a25 31.204). Clean and artifacts: LSM+TB - LSM +0.013 to +0.024,
  every CI above 0; pick accuracy clean 0.986 -> 0.999, artifacts 0.95-0.99 -> 0.97-1.00.
  LSM+TB - a25 there is now -0.001 to -0.013 (worst ghosting/sev -0.013 [-0.016, -0.010];
  motion/sev -0.008), from the non-tie wrong picks that remain (accuracy 0.97 on those
  two). Misalignment: misalign1 -0.003 (0.2% of items switched, a few correct picks lost),
  misalign2/3 and f15/f25 unchanged, f05 -0.002 (n.s.; 19% switched, but at shift 0.5
  offsets 0 and -1 are both right). Val shows the same pattern (mean 31.805 -> 31.815).
- First attempt stopped at a sanity assert (the eps = 1 endpoint must equal a25): it
  differs by 6e-7 dB because items the LSM sends to 0 keep their own PSNR. Tolerance set to
  1e-3 before any test number was computed; the failed run's backup was deleted from the
  volume together with its SHA256SUMS and README lines.
- CPU pod `ccmri-tb` (2 vCPU, 8 GB, $0.08/h, EU-RO-1, volume attached, runpod/base image:
  Python 3.8, numpy 1.17.4 from apt), about 18:23-18:35 ET, about $0.02. No Jupyter on that
  image: files went in through the web terminal (hash-checked), results came out through a
  short-lived `http.server` on port 8888 serving only the two result files (hash-checked).
- Files: `scripts/lsm_tiebreak.py`, `results/v2/lsm_tb.txt` (sha256 first 16
  46d58b14335c2aa4, same as on the pod). The JSON (per-eps val grid, per-condition results
  with CIs; 9fef41baea7dd4c4) is in `lsm_tb_v2.tar` on the volume.

### 16d. End-to-end fine-tune of LSM and a25, with a control (12-16/17)

Plan approved before the run (Claude Doc "端到端：LSM 和 a25 联合 fine-tune，带对照组，先 val 后 test").

- Code: `scripts/finetune_e2e.py`. The pair runs as at evaluation: the LSM picks
  an offset (`slice_match.pick_offset`, ties to 0), `eval_ctx.hybrid_input` re-centres the
  other source's window, and a25 reads it. Arm A (joint): both nets train, straight-through
  (the forward pass uses the hard pick, the gradient reaches the LSM through the
  softmax-weighted sum of the 7 re-centred inputs), loss L1 + (1 - SSIM) + 1.0 CE(offset).
  Arm B (frozen, control): the LSM is frozen, and a25 trains on its hard picks with
  L1 + (1 - SSIM). Both arms: init from a25 `nafnet32_ctx3_anchor_seed0` and LSM `lsm_seed0`,
  a25's own data recipe (W = 6 windows so every re-centring keeps 7 slices; sampling epochs
  20-22), 3 epochs = 6,765 steps, batch 16, AdamW wd 1e-4, a25 lr 5e-5 (LSM 1e-4 in A),
  warmup 200, cosine to 1e-6, bf16, seed 0. Last step saved as `best.pt` (not selected).
  Evaluation: `scripts/eval_lsm.py --tiebreak` with the fine-tuned pair, on the same items
  and windows as the stored results; `scripts/e2e_summary.py` compares per item with a25,
  LSM+TB (16c) and the other arm.
- One change from the plan, made after the smoke test and before the full run: each net's
  gradient is clipped on its own (norm 1). In the smoke test both arms showed batch-mean CE
  around 2.7 from a few over-confident items, and a shared clip would have shrunk a25's step
  in A only.
- Checks before the run: archive and code hashes; 30 steps per arm (finite losses,
  checkpoint round trip exact); the original pair with `--tiebreak` on val (stride 97)
  reproduces the stored LSM+TB, with 0 offset mismatches of 4,830 and |d| <= 0.014 dB.
- Training: A 40.7 min, B 38.8 min (0.34 / 0.33 s per step).
- Val (`results/v2/e2e_val.txt`), equal-weight mean over 15 conditions: a25 31.116,
  primary 31.582, LSM+TB 31.815, A 31.859, B 31.859.
  - A - LSM+TB is +0.0445 [+0.039, +0.050]. It is +0.050 to +0.075 on the 12 integer
    conditions (every CI above 0) and -0.035 to -0.037 on f05/f15/f25 (CIs below 0).
  - A - B is +0.0001 [-0.0016, +0.0018]. Per condition |A - B| <= 0.003, and every CI
    includes 0. Pick accuracy is the same in both arms (clean 0.999; motion/ghosting sev about
    0.97).
  - Pre-set criteria: (i) A above LSM+TB: met. (ii) No condition below -0.05: met; worst is
    f05 at -0.037. (iii) A above B with the CI above 0: not met. So only A went to test.
- Test (`results/v2/e2e_test.txt`), A only: mean 31.927 vs LSM+TB 31.886, primary
  31.650, a25 31.204.
  - A - LSM+TB is +0.041 [+0.036, +0.045]. Integer conditions +0.044 to +0.072, every CI
    above 0; f05/f15/f25 -0.037 to -0.038, CIs below 0. On f05, A is 0.020 below a25.
- Reading: the gain over LSM+TB comes from three more epochs of a25 at a low learning
  rate, and the frozen control gets all of it. Training the matcher jointly adds nothing
  measurable. The extra fine-tuning sees integer offsets only, and it costs about
  0.035 dB on the fractional (half-slice) conditions. The two-stage pipeline (LSM with ties
  to 0, then a25) needs no end-to-end training. A longer or restarted a25 schedule is a
  separate question about a25's training length, not about alignment.
- Pod `ccmri-e2e` (RTX PRO 4500 Blackwell 32 GB, about 24 CPUs, 62 GB RAM, EU-RO-1, volume
  attached, $0.73/h) ran from about 21:14 ET on 12-16 to 03:27 ET on 12-17, about 6.2 h
  and $4.5. The chain (`run_e2e.sh`: train A, train B, val
  evals, summary, test of A, final backup) needed no intervention. Results were copied off
  through the JupyterLab contents API; JSON numeric leaves and weighted sums were checked,
  and all four result files are byte-identical to the pod's. The pod was terminated right
  after.
- Files: `scripts/finetune_e2e.py`, `scripts/e2e_summary.py`, `scripts/check_tb.py`,
  `scripts/eval_lsm.py` (`--tiebreak`), `slice_match.pick_offset`,
  `results/v2/e2e_{val,test}.{json,txt}`. Checkpoints of both arms, train logs, per-item
  NPZ and logs are in `e2e_v2.tar` on the volume.

### 16e. Arm C: non-integer offsets in training (12-17)

Plan approved before the run (Claude Doc "Arm C：训练加入连续 offset，针对半 slice 错位（val 定，test 确认）").
It targets the largest remaining gap: the half-slice conditions misalign_f05/f15/f25
are about 1.26 dB below clean, because after the LSM's nearest-integer pick half a slice
of partial volume remains, and a25 never saw that.

- Code: `scripts/finetune_e2e.py --frac-prob 0.5`. Half of the misaligned training
  samples take a non-integer offset U(0, 3) with the same sign, built with
  `context.frac_shift` / `window_frac` (the interpolation the eval-only misalign_f
  conditions use). A separate generator makes this choice, so with `--frac-prob 0` the data
  are byte-identical to arms A and B. Arm C is otherwise arm B: LSM frozen, init from a25
  and the LSM, 3 epochs, lr 5e-5, seed 0, per-net clipping. Reference on val: B (16d,
  integer offsets only). `scripts/frac_summary.py` compares per item with B, LSM+TB and
  a25. Group means (fractional 3, integer 12, all 15) weight conditions equally, with a
  joint subject bootstrap.
- Criteria fixed before the run (val, C - B): (a) fractional mean >= +0.10 dB with CI above
  0; (b) integer mean >= -0.02 dB and no integer condition below -0.05. Test only if both
  held.
- Checks: `scripts/check_frac.py`. With `--frac-prob 0`, 64 of 64 samples are identical to
  the integer-only dataset. With `--frac-prob 1`, 98 of 98 misaligned samples have
  non-integer shifts (|shift| 0.02-2.99, median 1.56). The 30-step smoke run and the
  checkpoint round trip were clean.
- Training: 38.8 min (0.33 s per step).
- Val (`results/v2/frac_val.txt`): mean(15) C 31.875, B 31.859, LSM+TB 31.815, primary
  31.582, a25 31.116. Pick accuracy is identical to B (same frozen LSM).
  - Fractional: C - B is +0.086 [+0.072, +0.102] (f05 +0.084, f15 +0.088, f25 +0.088).
    C - LSM+TB is +0.049.
  - Integer: C - B is -0.0026 [-0.0043, -0.0009]; worst is motion/sev at -0.005. C -
    LSM+TB is +0.062.
  - All 15: C - B is +0.015 [+0.012, +0.019].
  - Criteria: (a) not met (+0.086 is below +0.10; the CI upper end is +0.102); (b) met. So
    C was not run on test, and these are val numbers only.
- Reading: training on partial-volume shifts helps the half-slice conditions by about
  0.09 dB, at a cost of about 0.003 dB elsewhere. That is under 7% of the 1.3 dB gap
  between the half-slice conditions and clean (C: f25 31.300 vs clean 32.600). The gap
  looks mostly like missing information (the right slice is not in the input, and
  interpolated neighbours cannot restore it) rather than a training-distribution mismatch.
  This is an interpretation, not tested here.
- Pod `ccmri-frac` (RTX PRO 4500 Blackwell 32 GB, about 10 CPUs, 62 GB RAM, EU-RO-1, volume
  attached, $0.73/h) ran from about 11:13 to 13:17 ET on 12-17, about 2.1 h and $1.5. The chain (`run_frac.sh`: train, val eval, summary,
  decision, final backup) needed no intervention. The result files were copied off through
  the JupyterLab contents API; the JSON numeric-leaf count and weighted sum were checked,
  and both files are byte-identical to the pod's. The pod was terminated right after.
- Files: `scripts/finetune_e2e.py` (`--frac-prob`, `--frac-max`), `scripts/frac_summary.py`,
  `scripts/check_frac.py`, `results/v2/frac_val.{json,txt}`. The checkpoint, train log,
  per-item NPZ and logs are in `frac_v2.tar` on the volume.

## 17. Is per-slice re-selection needed? Pooling MI over the series (12-23)

A review of the paper (12-22) noted that no baseline uses the whole volume, while the
data preparation itself aligns every subject with a 3D rigid registration. Two checks from
the stored per-item results (no network run), each with a reading fixed before the run.

### 17a. One displacement for the whole series

`scripts/volume_mi.py`, results `results/v2/volume_mi.{txt,json}`. The stored per-slice NMI
of `gate2_v2.tar` is averaged over the slices of a series (subject, anchor contrast, other
contrast, signed shift: median 45 slices without and 22 with a shift) and one offset is
picked for all of them.

- Reading fixed before the run: if the pooled pick is right for >= 98% of the items in clean
  and misalign1-3 (test), a displacement shared by the whole series is solved by pooling,
  and the difficulty of the benchmark comes from deciding per slice. **Met**: 0.996 /
  0.990 / 0.992 / 0.998, against 0.821 / 0.821 / 0.821 / 0.911 per slice.
- Test PSNR (a25 network):

  | condition | a25 | primary (paper) | LSM + tie-break | volume-level MI |
  | --- | --- | --- | --- | --- |
  | clean | 32.593 | 32.562 | 32.592 | 32.582 |
  | misalign1 | 30.561 | 31.293 | 32.576 | 32.564 |
  | misalign2 | 29.987 | 31.856 | 32.582 | 32.571 |
  | misalign3 | 29.506 | 32.233 | 32.589 | 32.589 |
  | mean of 15 | 31.204 | 31.650 | 31.886 | 31.865 |

  Volume-level MI minus primary: +1.271 / +0.715 / +0.356 dB at 1 / 2 / 3 slices, and it is
  not below primary by more than 0.03 dB in any condition (half-slice offset: -0.028).
- Per-slice MI errors are shared by neighbouring slices: pooling 5 or 15 consecutive stored
  slices gives only 0.849 or 0.875 on clean; the whole series is needed.
- Only a displaced T1 can occur in IXI (PD and T2 share their geometry). On those items
  primary - a25 is +0.433 / +1.226 / +1.793 dB, against +0.732 / +1.870 / +2.728 on all.
- Wrong anchor under misalignment: primary is 2.67 / 4.19 / 4.51 dB below blind.
- Detection of misalignment against clean: the MI margin is better than LOSO at 1 slice
  (AUROC 0.935 vs 0.867; true positives 0.792 vs 0.404 at the threshold with 5% false
  positives on clean val). It does not see the artifacts (AUROC 0.50-0.57), LOSO does
  (up to 0.930).
- Half-pixel hypothesis for the header offset (predicted |tx| about 0.47 mm at Guys and HH
  and 0 at IOP; ty about 0; |tz| about 0.47 mm): medians tx -0.53 / -0.42 / -0.17, ty
  +0.04 / +0.40 / +0.02, tz -0.28 / -0.62 / +1.90 mm. tx fits; ty at HH and tz do not. Not
  confirmed; it stays out of the paper.

### 17b. Only a block of the series displaced

`scripts/block_mi.py`, results `results/v2/block_mi.{txt,json}`. A contiguous block (10-100%
of the stored slices of a series) takes the results of misalign1-3, the rest those of clean.
Added to the per-slice and whole-series picks: a Potts path (dynamic programming, one
offset per slice with a price per change and per non-zero offset, both fitted on val: 0.02
and 0.002, inside the grid).

- Reading fixed before the run: learned per-slice matching has a use that pooling does not
  cover if, on test, LSM + tie-break beats Potts by >= 0.1 dB with the CI above 0 for at
  least one displacement at a block of half the series or less. **Met** in all 9 scenes:
  +0.211 to +0.575 dB, lowest CI bound +0.178.
- Test PSNR over all slices of the series:

  | displaced | block | a25 | primary | whole series | Potts | LSM + tie-break |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1 slice | 25% | 32.093 | 32.244 | 32.037 | 32.175 | 32.588 |
  | 1 slice | 50% | 31.590 | 31.940 | 31.586 | 32.012 | 32.587 |
  | 2 slices | 50% | 31.309 | 32.251 | 30.981 | 32.170 | 32.588 |
  | 3 slices | 50% | 31.076 | 32.416 | 30.857 | 32.298 | 32.590 |
  | 1 slice | 100% | 30.561 | 31.293 | 32.559 | 32.019 | 32.576 |

  LSM + tie-break stays at 32.58-32.59 dB in every scene; one offset for the series falls
  below a25 when half of the series is displaced.
- Limits: (1) the stored series hold about a quarter of the slices, so pooling has less to
  work with than in a full volume; 17a suggests that denser neighbours add little, but this
  was not run. (2) At the edge of a block the stored candidate slices assume that the
  neighbours moved too. (3) A displaced block of sagittal slices is what a movement leaves
  in a series acquired slice by slice in that plane. IXI's PD and T2 are axial, so this is a
  simulation, not a situation of this dataset. (4) Synthetic, integer offsets, right anchor.

### 17c. Reading for the paper

- For the scenario the paper describes (a series displaced as a whole) a standard pooled MI
  search is better than the proposed per-slice re-selection with its gate. The paper has to
  report it as a baseline.
- Per-slice matching is useful where one offset per series is wrong. There the learned
  matcher is the method that works. The paper's MI re-selection with the gate is 0.07-0.16
  dB better than the Potts path for blocks up to a quarter of the series, and worse for
  blocks of three quarters or more.
- LOSO remains the only one of the two scores that sees the artifacts; for misalignment the
  MI margin is the better detector.
- Pod `ccmri-volume-mi` (CPU, 2 vCPU, 8 GB, EU-RO-1, volume attached, $0.08/h) ran about 10
  min on 12-23, under $0.02. Scripts were fetched from this repository by commit and
  hash-checked; the archives were hash-checked before extraction; the result files here are
  byte-identical to the pod's. The pod was terminated right after the backup.

### 17d. The same with every slice of the volumes; numbers for the paper

`scripts/full_mi.py` (run by `scripts/run_full_mi.sh`), results `results/v2/full_mi.{txt,json}`;
`scripts/lsm_example.py`, result `results/v2/lsm_example.json`. 17a and 17b had only the
stored test slices of each condition to pool. Here the per-slice NMI is computed again from
`slices_v2.tar` for every slice of the evaluated part of each volume (90 per series, median)
and every candidate, so a series is pooled whole. The recomputed values match the stored ones
to 3.6e-07. The Potts weights are fitted again on val: 0.08 per change, 0.002 per non-zero
offset. No network was run except the matcher on the example item (Fig. 1).

- Both readings were fixed before the run and met: (a) one offset per series is right for >=
  98% of the items (test 0.9986 clean, 0.9986 / 0.9986 / 0.9993 at 1 / 2 / 3 slices; 695 of
  696 clean series); (b) LSM + tie-break beats Potts by >= 0.1 dB with the CI above 0 in at
  least one of the nine scenes with a block of at most half the series (all nine).
- Whole series displaced: series MI 32.59 dB at every whole offset; LSM + tie-break is 0.017 /
  0.011 / 0.004 dB below it at 1 / 2 / 3 slices.
- Block of at most half the series, test, LSM + tie-break minus the other policy:

  | policy | all pairs | T1 displaced |
  | --- | --- | --- |
  | Potts (smoothed MI) | +0.204 to +0.582 | +0.084 to +0.151 |
  | per-slice MI with the gate | +0.061 to +0.634 | +0.019 to +0.167 |
  | the better of the two in each scene | +0.061 to +0.582 | +0.019 to +0.151 |

  Every CI is above 0. The gated per-slice MI is the stronger baseline at 2 and 3 slices and
  for small blocks at 1 slice, so the paper reports the margin over it as well, and the
  abstract gives the margin over the better of the two.
- Pod `ccmri-full-mi` (CPU, $0.08/h) ran about 10 min on 12-23, under $0.02; scripts fetched by
  commit and hash-checked, results copied out and hash-checked, pod terminated after the backup.

### 17e. Seeds of the slice matcher

`scripts/run_lsm_seeds.sh` (training of matcher seeds 1 and 2 with the recipe of seed 0, then
`scripts/eval_lsm_seeds.py` and `scripts/lsm_seeds_summary.py`), results
`results/v2/lsm_seeds.{txt,json}`, `lsmseeds_test.json`, train logs in `results/v2/raw/lsm_seeds/`.
Test split, matcher seeds 0-2 (l0-l2) with a25 seeds 0-1 (a0, a1), ties to offset 0. The PSNR of a25
depends only on the picked offset, so a25 was run only for picks without a stored result.

- Checks: l0_a0 reproduces `full_mi.json` to 0.0000 dB; stored result against the network at
  most 0.014 dB per item, mean at most 0.0009 dB.
- Matcher seeds 0-2 with a25 seed 0: gain over a25 +2.013 / +2.593 / +3.082 dB at 1 / 2 / 3
  slices, -0.002 to -0.014 dB on clean and artifact inputs; SD of the PSNR at most 0.0039 dB
  (severe motion). Pick accuracy 0.982-0.984 / 0.985-0.986 / 0.998 at 1 / 2 / 3 slices, 0.999 on clean
  inputs, lowest 0.961 (seed 2, severe motion).
- Mean of the 15 conditions: 31.886 / 31.886 / 31.883 (a25 seed 0), 31.898 / 31.899 / 31.894
  (a25 seed 1); a25 alone 31.204 / 31.214, gated MI 31.650 / 31.662.
- Blocks of at most half the series: LSM minus the better MI policy 0.055 to 0.582 dB over all
  six pairs, 0.017 to 0.151 dB with T1 displaced, every CI above 0.
- The readings were fixed before the run for l1_a0, l2_a0 and l1_a1 (see the docstring of
  `lsm_seeds_summary.py`): (a) within 0.05 dB of clean at 1 / 2 / 3 slices, (b) at most 0.05 dB below
  a25 elsewhere, (c) better than gated MI in all 15 conditions, (d) better than smoothed and gated
  MI in the nine block scenes. All met. In the extra pair l2_a1, (c) fails in one condition:
  offset 0.5, +0.008 dB, CI -0.002 to +0.018. The paper says so.
- Pod `ccmri-lsm-seeds` (RTX PRO 4000, $0.57/h) ran about 2 h on 12-23, about $1.2: training
  9.4 and 9.2 min, evaluation about 88 min. Code fetched by commit and hash-checked, archive and copied
  results hash-checked, pod terminated after the backup.
- Speed test on the same pod for the next step: AGI-Net (`configs/aginet_task2b_blind_seed0.yaml`)
  trains at 0.48 s/step with 15 GB of GPU memory on the RTX PRO 4000.

### 17f. A published network as baseline: AGI-Net

AGI-Net (Song et al., TMI 2026) predicts offsets of its kernels within the slice, per channel group. The
authors' repository holds the rolling operator only, without a licence, so `published.py` is written from the
paper; channel widths are not given there and were set by its parameter counts (19.16 M here,
19.15 M in the paper; n = 1 to 16 agree within 0.05 M). `scripts/run_aginet.sh`: blind Task 2b training with
the data, recipe and seed of `nafnet32_task2b_blind_seed0`, then `scripts/eval_published.py` on test: both
networks alone, and with the slice that the matcher (seed 0) picked as the other source's input, no
retraining. Results `results/v2/published_test.{json,txt}`, validation curve `results/v2/raw/aginet/`.

- One difference from the reference run: the best epoch was chosen on every 4th validation item to save
  time. The last epoch was the best, as for the NAFNet-32.
- Checks: the blind NAFNet-32 reproduces its stored PSNR within 0.046 dB per item in every condition.
- Clean 32.531 (NAFNet-32 32.434). Loss at 1 / 2 / 3 slices 3.30 / 5.63 / 6.95 dB (NAFNet-32 3.26 / 5.57 /
  6.87). With the matcher 32.516 / 32.521 / 32.525, 0.005 to 0.015 dB below its clean PSNR;
  -0.001 to -0.007 dB on clean and artifact inputs. Mean of 15: 30.128 alone, 31.708 with the matcher
  (NAFNet-32 30.122 and 31.687; a25 with the matcher 31.886).
- Readings fixed before the run: (a) AGI-Net alone loses at least 2 dB at 1 / 2 / 3 slices, (b) with the matcher
  it is within 0.3 dB of its clean PSNR. Both met.
- What it says about a25: behind the matcher, the 2D networks lie only 0.06 to 0.16 dB below a25 at 1-3
  slices. Most of the correction comes from the slice, not from the context network.
- Pod `ccmri-aginet` (RTX PRO 4000, $0.58/h with disk, EU-RO-1), 20:34 ET 12-23 to 07:43 ET 12-24, about $6.4: check of one
  condition 32 min, training 6.5 h, evaluation 3.8 h. Copied results hash-checked, backup checked, pod
  terminated.

## Archives on the RunPod network volume

Volume `ccmri-v2-archive` (ID `ixarjvnfvk`, EU-RO-1, 30 GB), directory `/ccmri_v2/`, with
`README.txt` and `SHA256SUMS` (full hashes). Readable without a pod through the S3 endpoint
`https://s3api-eu-ro-1.runpod.io`, bucket `ixarjvnfvk` (needs an S3 key). RunPod does not
recommend the volume for long-term storage: keep a second copy.

| File | Size | Contents | sha256 (first 16) |
| --- | --- | --- | --- |
| `slices_v2.tar` | 10.7 GB | data v2 slice stacks | a6b769ce07f85e35 |
| `pod1_v2.tar` | 2.3 GB | seeds 1-2 Task 2b, Task 1 U-Net/NAFNet | faf78eb1973216c5 |
| `pod2_v2.tar` | 1.7 GB | seed 0 Task 2b and probes, 2.5D, Restormer Task 1 | 143642ab814b3e86 |
| `pod3_v2.tar` | 242 MB | Restormer Task 2b | c735fa4bd4c47126 |
| `hyb_v2.tar` | 32 MB | hybrid val/test JSON, per-item NPZ, logs, code | c23df35157b3b3db |
| `gate2_v2.tar` | 31 MB | per-item MI scores, gate fit, logs, scripts | cf469cb26489c673 |
| `seed1hyb_v2.tar` | 860 MB | a25 seed 1 run, seed-1 hybrid val/test, gate fit, logs | b4fa1fdc4a74c17c |
| `examples_v2.tar.xz` | 0.8 MB | example-figure arrays, script, log | d32276d2bc0a1ca5 |
| `regresmeta_v2.tar` | 138 MB | told-slab-thickness regres fine-tune: best.pt, train.log, eval JSON, run log, MANIFEST | 90c7677631d09f2c |
| `lsm_v2.tar` | small (16 files) | slice matcher pilot: `runs/lsm_seed0` (last.pt, train.log), train/eval logs, val JSON + per-item NPZ, code, setup logs, MANIFEST | in `SHA256SUMS` (checked on write; not copied here) |
| `lsm_test_v2.tar` | small | slice matcher test eval: log, test JSON + per-item NPZ, setup log, MANIFEST | 9f4285d1f55167e6 |
| `lsm_tb_v2.tar` | small | tie-break toward offset 0: result JSON and text, script, MANIFEST | 355df1f5387e6fd9 |
| `e2e_v2.tar` | not checked | end-to-end fine-tune: a25 best.pt (last step) and lsm.pt of the joint and frozen arms, train logs, val/test eval JSON + per-item NPZ, summaries, code, logs, MANIFEST | abd24b380688e6db |
| `frac_v2.tar` | not checked | arm C (non-integer offsets in training): a25 best.pt (last step) and lsm.pt, train log, val eval JSON + per-item NPZ, summary, code, logs, MANIFEST | 6a4f68ca5201f856 |
| `volume_mi_v2.tar` | small | volume-level MI baseline (17a): text, JSON, script, `qc_v2.json`, MANIFEST | 248b806c3aa08d78 |
| `block_mi_v2.tar` | small | displaced blocks (17b): text, JSON, scripts, MANIFEST | f2d9d9f074c058f0 |
| `full_mi_v2.tar` | 7.2 MB | whole-series MI and displaced blocks with every slice (17d): text, JSON, matcher scores of the example item, per-slice NMI, scripts, MANIFEST | in `SHA256SUMS` (not copied here) |
| `lsm_seeds_v2.tar` | not checked | matcher seeds 1 and 2 (17e): last.pt, train logs, per-item test results of all six pairs, summary, code, logs, MANIFEST | in `SHA256SUMS` (not copied here) |
| `aginet_v2.tar` | not checked | blind AGI-Net (17f): best.pt, last.pt, train log, per-item test results of both networks alone and behind the matcher, code, logs, MANIFEST | 0e2186bef8cb6178 |
