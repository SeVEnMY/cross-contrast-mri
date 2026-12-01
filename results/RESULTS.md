# Task 1 Results — Run Records

Synced from the RunPod pod on 2026-12-01. Each run folder holds the raw
`metrics.jsonl` (per-epoch validation metrics) and `train.log` exactly as
written on the pod; `chain-logs/` holds the sequential chain drivers' logs.
Checkpoints (`best.pt` / `last.pt`) are **not** in git — they live on the pod
only (each is ~315–415 MB).

## Metric protocol (read before comparing numbers)

All metrics are computed on the **validation split**, in **z-score space**
with **data_range = 8.0** (z-score window [−4, +4]), PSNR brain-masked,
SSIM masked-mean, LPIPS on a fixed 12-val-subject subset. Per-epoch values
are the average over the three target contrasts (T1/T2/PD). These numbers
are **not comparable** to literature values computed in [0,1]-normalized
space; they are valid for internal, same-protocol comparisons only.
The test split is touched only for final paper numbers.

## Per-run results (best epoch, selected by val PSNR)

| Run | Epochs | Best epoch | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| unet_task1_seed0 | 20 | 14 | 29.9087 | 0.7525 | 0.0826 |
| unet_task1_seed1 | 20 | 13 | 29.8873 | 0.7515 | 0.0844 |
| unet_task1_seed2 | 20 | 19 | 29.9022 | 0.7524 | 0.0823 |
| nafnet32_task1_seed0 | 20 | 18 | 29.7242 | 0.7462 | 0.0754 |
| nafnet32_task1_seed1 | 20 | 17 | 29.7178 | 0.7455 | 0.0764 |
| nafnet32_task1_seed2 | 20 | 18 | 29.6952 | 0.7444 | 0.0763 |
| restormer_task1_seed0 | 2 of 20 (partial, still running) | 1 | 29.3010 | 0.7377 | 0.0930 |

## 3-seed summary (best-epoch values, mean ± std)

| Model | PSNR | SSIM | LPIPS |
|---|---|---|---|
| U-Net | 29.90 ± 0.01 | 0.7521 ± 0.0006 | 0.0831 ± 0.0012 |
| NAFNet-width32 | 29.71 ± 0.02 | 0.7454 ± 0.0009 | 0.0760 ± 0.0005 |

Reading: U-Net's +0.19 dB PSNR lead is a real gap, not noise — per-model
seed std is only 0.01–0.02 dB, and the ordering holds in all three seeds.
NAFNet is clearly ahead on perception (LPIPS ≈ 9% lower). Per-contrast
pattern is the same for both models: PD easiest (~34.2 dB), T2 next
(~31.2–31.4 dB), T1 hardest (~23.8–24.1 dB, SSIM ~0.54–0.55). Full
per-contrast numbers are in each run's `metrics.jsonl`.

## Status

- U-Net seeds 0–2 and NAFNet-width32 seeds 0–2: **complete** (20 epochs each).
- Restormer seed 0: **still running** at sync time — see
  `restormer_task1_seed0/PARTIAL.txt`. Its records here are a mid-run
  snapshot and will be replaced by a final sync.
- SynDiff (bounded T1↔T2 reference run): queued behind Restormer, not yet
  started at sync time; no records yet.
