# Training — environment, recipe, and metric conventions

Week-1 scope: **Task 1 baselines only** (missing-contrast synthesis, clean
inputs): U-Net and NAFNet-width32, seed 0 first. Task 2 / the proposed
method come in week 2 (DESIGN.md sections 3–4). The baseline table is
completed by the overnight queue of 2026-12-01 (U-Net / NAFNet seeds 1–2,
Restormer seed 0, then a bounded SynDiff reproduction) — see
"Overnight baseline-completion queue" below.

## Environment (RunPod RTX 5090 pod)

- Training python: `/workspace/venv-train` — a venv created with
  `--system-site-packages` over the RunPod PyTorch template's system
  python (torch 2.8.0+cu128, torchvision 0.23.0, numpy 2.5.4, PyYAML,
  Pillow), with `lpips` pip-installed into the venv. The preprocessing
  venv (`/workspace/venv`, SimpleITK/nibabel, no torch) is *not* used for
  training.
- Run from the project root (`/workspace/work` on the pod):
  `/workspace/venv-train/bin/python train.py --config configs/<run>.yaml`
- Outputs: `runs/<run_name>/` — `train.log`, `metrics.jsonl` (one record
  per epoch), `last.pt` / `best.pt` (best = val PSNR avg), `samples/`
  (per-epoch prediction grids).

## Shared recipe (identical for every baseline; configs/ is canonical)

- Input 2 channels (the two available contrasts), output 1 (the target);
  target contrast drawn uniformly from {t1, t2, pd} per sample
  (seeded by (seed, epoch, slice index)); horizontal-flip augmentation
  (p=0.5, same flip for all contrasts).
- Loss: `L1 + 1.0 * (1 - SSIM)`, full image, in z-score space — the
  standard restoration surrogate. (Evaluation metrics, by contrast, are
  masked; see below. The loss/eval difference is deliberate and normal:
  the loss is a surrogate, the metrics are the paper's protocol.)
- AdamW, lr 2e-4, betas (0.9, 0.999), weight decay 1e-4, grad-clip 1.0;
  linear warmup 500 steps, cosine decay to 1e-6 over the run.
- Batch 16 at 256×256, bf16 autocast (AMP), TF32 enabled, cudnn benchmark.
- Epoch = one pass over all train-split slices (403 subjects, ~36.3k
  slices, 2,267 steps at batch 16). Epoch count is fixed across baselines
  and set from the smoke-test step-time projection (see run logs);
  consistency across baselines matters more than squeezing any one model.
  Measured on the pod (full-data timing runs, 2026-11-30): U-Net
  0.08 s/step, NAFNet-width32 ~0.165 s/step, full-val overhead ~1.5 min
  per epoch -> 20 epochs ≈ 1.5 hr (U-Net) / ≈ 2.6 hr (NAFNet). Epochs
  finalized at 20 for both. Restormer (timing run 2026-12-01, step
  times from log-timestamp intervals — the in-log EMA understates
  them): 1.53 s/step, full-val overhead 6.6 min per epoch -> 20 epochs
  ≈ 21.5 hr. Restormer is ~8.5x NAFNet-width32's FLOPs at 256x256,
  which the step times reflect; it trains at the shared batch 16 only
  because of per-block gradient checkpointing (a pure memory measure,
  see models.py) — without it, activations exceed 32 GB (the official
  recipe trains on 128x128 crops).
- Seeds fix weight init, shuffle order, and target/flip draws. Runs are
  not bitwise deterministic (AMP/cudnn benchmarking).

## Metric conventions (the paper must state these)

All metrics are computed **in the z-score space** of the stored slices
(prep_slices.py z-scores each volume inside its brain mask), on the
**validation split** during training (test split is touched only for
final numbers), per target contrast and averaged:

- **PSNR / SSIM use data_range = 8.0**, i.e. the z-score window
  [-4, +4]. PSNR: per-sample MSE over brain-mask pixels only. SSIM:
  gaussian window 11 / sigma 1.5 SSIM map, averaged over brain-mask
  pixels. (Absolute values are therefore not comparable to papers that
  normalize to [0, 1]; the convention is fixed across all our models.)
- **Brain mask**: prep_slices.py does not persist its 3D mask, so eval
  re-derives a per-slice mask from the target contrast: background in a
  z-scored slice is a constant (the corner value), mask =
  `slice > corner_median + 0.3`. Validated on IXI002 (mask fraction
  0.30–0.56, mean 0.48, across middle slices).
- **LPIPS** (AlexNet): computed on full (unmasked) slices mapped from
  [-4, +4] to [-1, +1] (`x/4`, clamped), single channel replicated to 3.
  During training, LPIPS is computed on a fixed subset (first 12 val
  subjects, all slices × 3 targets); PSNR/SSIM always use the full val
  split.

## Model provenance

- U-Net: standard architecture, implemented in `models.py`
  (GroupNorm + SiLU, bilinear upsampling; base width 64).
- NAFNet: clean-room implementation in `models.py` of Chen et al.,
  "Simple Baselines for Image Restoration", ECCV 2022, using the width-32
  configuration of the official repository's SIDD model
  (enc [2,2,4,8], middle 12, dec [2,2,2,2]; the GoPro width-32 config in
  the same repository is a different, asymmetric layout). Written from
  the paper's description; no code copied from the official
  (MIT-licensed) repository. Both baselines predict the target directly —
  no identity residual exists for cross-contrast prediction.
- Restormer: clean-room implementation in `models.py` of Zamir et al.,
  "Restormer: Efficient Transformer for High-Resolution Image
  Restoration", CVPR 2022, in the official configuration (dim 48,
  encoder/latent blocks [4, 6, 6, 8], 4 refinement blocks, heads
  [1, 2, 4, 8], GDFN expansion 2.66, WithBias LayerNorm, bias-free
  convs; 26.1M params in our 2-in/1-out adaptation, matching the
  official 26.13M). Blocks are MDTA (channel-transposed attention with
  depthwise-conv QKV) + GDFN; resampling reuses the PixelUnshuffle /
  PixelShuffle modules. Written from the paper's description; no code
  copied from the official (Apache-2.0) repository. Two documented
  deviations, both forced by our task rather than preference: (i) the
  paper's global input residual is dropped (different in/out
  contrasts, as for the other baselines); (ii) per-block gradient
  checkpointing at batch 16 on full slices (memory only — see above).

## Overnight baseline-completion queue (launched 2026-12-01 05:27 UTC)

`scripts/run_overnight1.sh` on the pod, sequential, continues past a
failed run (exit codes logged to `runs/overnight1_chain.log`):

| # | run | projected duration |
|---|-----|--------------------|
| 1 | unet_task1_seed1 | ~82 min |
| 2 | unet_task1_seed2 | ~82 min |
| 3 | nafnet32_task1_seed1 | ~149 min |
| 4 | nafnet32_task1_seed2 | ~149 min |
| 5 | restormer_task1_seed0 | ~21.5 hr |

then `scripts/run_overnight2_syndiff.sh` waits for the chain and starts
the SynDiff run below. Projected chain finish ≈ 2026-12-02 10:40 UTC;
projected total queue cost ≈ $25–30 at $0.70/hr.

## SynDiff reproduction (external code — NOT in this repo)

- Source: https://github.com/icon-lab/SynDiff (official PyTorch
  implementation of Özbey et al., "Unsupervised Medical Image
  Translation with Adversarial Diffusion Models", IEEE TMI 2023 /
  arXiv:2207.08208), cloned on the pod at `external/SynDiff`, commit
  `fff3d8449e8c7ba38339be2f9ffd4aa5572beb4b`. License: MIT-style,
  (c) 2022 ICON Lab (LICENSE file in the clone). The clone is an
  external dependency and is deliberately not vendored into this repo.
  Pod-side launch helper: `external/run_syndiff.sh` (env-parameterized;
  also not in this repo). Environment additions in `/workspace/venv-train`:
  `h5py`, `scikit-image`, `ninja` (SynDiff's StyleGAN-derived backbones
  JIT-compile a C++ extension; the venv bin dir must be on PATH when
  launching or torch cannot find ninja).
- Adaptation (`scripts/export_syndiff_data.py`, in this repo): SynDiff
  is a one-source→one-target, unpaired/cycle-consistent translator, so
  it cannot consume our 2-source Task 1 inputs; we reproduce it on the
  canonical IXI pair **T1↔T2** (both directions in one run, as in the
  paper). Data: our slices exported to SynDiff's `.mat` format
  (`data_<phase>_<CONTRAST>.mat`, variable `data_fs`, HDF5), values
  mapped from our z-score window [-4, +4] to [0, 1]; slices are stored
  transposed so SynDiff's loader returns them unflipped — the export
  round-trips through SynDiff's own `LoadDataSet` with max|diff| = 0.
  Splits are ours (train subjects from splits/train.txt; val = first
  3 val subjects capped to 128 slices, only to feed SynDiff's internal
  val loop).
- Bounded budget (documented deviation from the official recipe): the
  official IXI command trains 500 epochs at batch 1 on a small subset.
  A smoke run on the pod (2,000 slices, GPU shared with the baseline
  chain) measured **>4.5 s/step** — SynDiff's step runs ~12 network
  passes including 4-step diffusion sampling. Our run is therefore
  step-capped: **3,600 train slices (the first ~40 train subjects —
  comparable in size to the authors' published 40-subject IXI cohort)
  × 3 epochs = 10,800 steps** (launched with `--num_epoch 2`;
  SynDiff's loop runs num_epoch+1 epochs), ≈ 7–13.5 hr depending on
  the uncontended step rate, inside the ~14 hr cap. All other
  hyperparameters are the official IXI ones (batch 1, ngf 64,
  num_channels_dae 64, ch_mult 1 1 2 2 4 4, num_timesteps 4, EMA
  0.999, lr_d 1e-4, lr_g 1.6e-4, lazy_reg 10, R1 gamma 1).
- Metrics caveat: SynDiff's internal val PSNR uses its own
  mean-normalized [0, 1] protocol and is **not** comparable to our
  masked z-score metrics. Our benchmark numbers for SynDiff will be
  computed offline from its saved generator checkpoints
  (`gen_*_<epoch>.pth` / `content.pth` in
  `external/syndiff_out/syndiff_t1t2/`) under the metric conventions
  above, as single-source translations (T2→T1 and T1→T2).

## Task 2 — corrupted-source synthesis (implemented 2026-12-01, not yet run)

Code: `corruptions.py`, `reliability.py`, `train_task2.py`,
`eval_task2.py`, `configs/nafnet32_task2_{blind,oracle,inferred}_seed0.yaml`,
Task 2 datasets at the end of `data.py`. `train.py` is untouched. Status at
the time of writing: the corruption code and dataset logic were exercised
off-pod on synthetic data (numpy only); **nothing involving torch has been
run yet** — `scripts/smoke_task2.sh` is the first execution.

Decisions as implemented (the three open items in the project context,
taken at their recommended defaults; each is one config/code switch):

1. **Inferred-reliability supervision: direct.** A small head regresses
   the true per-source reliability (auxiliary L1, `loss.reliability_weight`);
   the synthesis loss also back-propagates into the head unless
   `task2.detach_reliability: true`.
2. **Corruption level: slice-level, online, on CPU** in the dataloader
   (`corruptions.py`, pure numpy; ~1–12 ms per slice). Ghosting and bias
   field match the TorchIO models; Rician matches the MONAI model; motion
   is an in-plane slice-FFT approximation of TorchIO `RandomMotion`.
   TorchIO/MONAI themselves are not dependencies.
3. **Reliability representation: one scalar per source**, broadcast to a
   constant map: 1 = clean, 0 = dropped, `1 - 0.9 * severity` if corrupted.

Things that differ from Task 1 and must be stated in the paper:

- **Target code.** Every Task 2 model also receives a one-hot of the
  target contrast (3 constant maps). With a source dropped, the target is
  no longer identifiable from the inputs ([T1, 0] could ask for T2 or PD).
  Task 1 baselines do not have this input, so Task 1 and Task 2 clean-input
  numbers come from slightly different models.
- **Training mix** per sample: 20% both clean, 15% one source dropped,
  65% one source corrupted (one of four artifact families, severity
  ~ U[0.05, 1]). Only one source is ever degraded.
- **Severity scale** (strength at severity 1; levels mild / moderate /
  severe = 1/3, 2/3, 1): Rician sigma = 20% of mean brain signal; bias
  peak log-gain 0.6 (gain 0.55–1.82); ghosting attenuates every n-th line
  (n in 4–10) by 80%; motion up to 8° / 8 px with 80% of k-space lines
  acquired while displaced. Rician / bias / ghosting are linear in
  severity by construction (measured mild/severe RMSE ratio 0.33–0.34 on
  real slices). Motion is not: its severity scales both amplitude and the
  displaced share of k-space (log-spaced band), and the nominal severity
  is then **warped by a calibration table** (`corruptions.MOTION_WARP`,
  fitted 2026-12-01 on 90 real val slices) so that the mean source-image
  RMSE grows linearly in severity. Before the warp the three levels were
  0.033 / 0.144 / 0.549 (linear band) — two flat levels and a cliff.
  Verify with `scripts/calibrate_corruptions.py --split train`.
- **Metric mask: `head_fov`, not Task 1's `head`.** Found 2026-12-01 from
  the smoke sample grids and measured with `scripts/diag_fov.py` (U-Net
  seed 0, 6 val subjects): the slices are **sagittal** (the "axial"
  wording elsewhere in this repo is wrong); the Task 1 "brain mask" is a
  head-foreground mask (scalp, face, neck); and T2/PD image a smaller slab
  than T1, so for a T1 target 20.6% of the mask has no source signal
  (PSNR 19.59 dB there vs 25.81 dB inside; 23.60 dB over the full mask).
  T2/PD targets are unaffected (0.0% / 0.1%). Task 2 metrics are computed
  inside the field of view common to all three contrasts
  (`data.metric_mask`). **Open decision:** whether the Task 1 table is
  re-scored under `head_fov` (no retraining:
  `eval_task2.py --run <task1 run> --only-clean --mask head_fov`) and
  whether a skull-stripped brain mask replaces both later.
- **No re-normalization** after corruption: the corrupted slice keeps the
  clean volume's z-score parameters.
- **Validation during training**: `clean` and `mixed` (a fixed
  pseudo-random artifact x level per item), full val split; `best.pt` is
  chosen on `mixed_psnr_avg`. The severity grid and keep-vs-drop
  comparison come from `eval_task2.py` afterwards; it also accepts Task 1
  checkpoints (keep conditions only) as the no-augmentation reference.

Pod smoke test (CPU only, separate clone, results pushed to the branch
`results/task2-smoke`): see the header of `scripts/smoke_task2.sh`.
