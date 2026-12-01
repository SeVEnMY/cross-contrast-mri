# Training — environment, recipe, and metric conventions

Week-1 scope: **Task 1 baselines only** (missing-contrast synthesis, clean
inputs): U-Net and NAFNet-width32, seed 0 first. Task 2 / the proposed
method come in week 2 (DESIGN.md sections 3–4).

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
  finalized at 20 for both.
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
