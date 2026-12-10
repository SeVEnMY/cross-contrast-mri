# Cross-Contrast MRI Restoration — Design Doc

Working title: **Restoring the Missing Contrast: Reliability-Conditioned
Cross-Contrast Reconstruction for Multi-Contrast MRI**

Status: design locked 2026-11-30 (project A, chosen by the user).
Purpose: a fast, self-contained paper → arXiv → the calling card for the
Yao Wang outreach. Companion project: BlueNeg (continues, not the focus).

## 1. Problem

Multi-contrast MRI protocols (T1, T2, PD/FLAIR) image the same anatomy with
different contrast weightings. In practice a contrast is often **missing**
(sequence skipped, time) or **corrupted** (motion, artifact) while the others
are clean. Standard cross-contrast synthesis assumes all inputs are clean and
one target is absent. We study the harder, clinically realistic setting:

- **Task 1 — missing-contrast synthesis:** predict contrast Y from the
  remaining clean contrasts.
- **Task 2 — corrupted-contrast restoration:** one *input* contrast is
  degraded (simulated motion ghosting / noise / bias field); predict the
  clean target anyway. The model is told *which* input is unreliable and
  *how much* (reliability conditioning), or must infer it.

The framing is the user's BlueNeg idea transplanted: contrasts are channels
with heterogeneous reliability; restore the bad channel from the good ones.
It does **not** collide with the Yao Wang group's pipeline (their MRI line is
k-space denoising / compressed-sensing reconstruction — Rep2Rep, GroupCDL,
longitudinal recon, low-field denoising; none of it is cross-contrast
synthesis/restoration).

**Positioning (revised 2026-11-30 after the literature/collision scan — all
three revisions approved by the user the same day).** The contribution is a
**problem setting + analysis**, not a new mechanism, and the paper must say
so early:
- Trust-weighted fusion is prior art (CACR-Net, JBHI 2021: per-source
  confidence maps weight each source's synthesized target — clean inputs, no
  corruption). Severity-conditioned multi-contrast *correction* exists
  (Xiong et al. 2026: estimated motion severity routes a MoE; IXI/HCP).
  Output-side uncertainty conditioning in synthesis exists (PURD, JBHI 2026;
  clean inputs assumed). Synthetic-artifact training for multi-contrast
  *correction* exists (OHANA, CBMS 2026). "Reliability-guided" synthesis
  phrasing is taken by ReDiff (ULF→HF translation, single input).
- The unoccupied cell: **cross-contrast synthesis where a source contrast is
  corrupted (not absent), with per-contrast reliability given (oracle) or
  inferred, and the oracle–inferred gap measured.** Motivation citation:
  Palo et al. 2026 concede "learning dependable quality signals remains an
  open challenge."
- **Inferred reliability is the mainline**; oracle reliability is the ceiling
  condition. The oracle–inferred gap is itself a reported finding, valuable
  whichever way it lands.

## 2. Data

- **IXI** (Imperial College; CC BY-SA 3.0; cite brain-development.org):
  ~580 healthy subjects with T1, T2, PD from 3 London sites (Philips 3T,
  Philips 1.5T, GE 1.5T — a built-in site/scanner shift for a robustness
  split). Direct tar download, no registration barrier. ~12 GB for T1+T2+PD.
- Preprocessing: resample all contrasts to the T1 grid; affine-register T2/PD
  to T1 per subject (SimpleITK, multi-resolution); brain mask via
  percentile-threshold + morphology on T1 (used for normalization stats, QC
  and metrics masking); intensity normalization per volume (z-score inside
  the mask); extract 2D slices along the first array axis (sagittal, not axial as first
  written; middle ~60% of slices), 256×256.
- **Preprocessing as-run corrections (2026-11-30, from the local pipeline
  run — these supersede the original scaffold):** (i) a do-no-harm guard
  keeps, per contrast, whichever resample (registered vs header-aligned) has
  higher masked NMI against T1, so registration can never worsen a subject —
  IXI headers are already well aligned and the guard picks identity for most
  contrasts; (ii) the exclusion check uses masked T1–T2 **NMI with a floor
  of 0.03**, NOT the scaffold's Pearson-correlation < 0.3 rule: a full census
  showed the correlation rule would have excluded 161/576 subjects (28%) in
  a site-biased way (49% of Guys vs 3% HH, 0% IOP), poisoning the site
  splits; the NMI floor catches only catastrophic failures (projected
  exclusions: 0); (iii) the first local download of the IXI tars was
  truncated at the tail (the cause of the initial MD5 mismatches vs the
  TorchIO references), corrupting the last subject, IXI662, in all
  contrasts. A re-download on the RunPod pod (2026-11-30) verified
  byte-identical to the TorchIO reference MD5s (T1
  34901a0593b41dd19c1a1f746eac2d58, T2 e3140d78730ecdd32ba92da48c0a9aaa,
  PD 88ecd9d1fa33cb4a2278183b42ffd749), and IXI662 passes gzip CRC in all
  three contrasts — it is recovered and included. The final preprocessing
  run (RunPod RTX 5090 pod, 10 sharded workers, same code and package
  versions as the validated local pipeline; an overlap subject, IXI002,
  reproduced bitwise-identically) used these canonical archives. 4
  further subjects are T1-only in the dataset itself. Usable cohort:
  **577 subjects with all three contrasts**; final run kept 577, excluded
  0 (final T1–T2 NMI min/median 0.0487/0.1307); splits 403 train / 58 val
  / 116 test, held-out IOP 73.
- **Split by subject, never by slice** (slice-level splits leak anatomy and
  inflate every published number — our rigor hook): 70/10/20 train/val/test,
  stratified by site. One extra test condition: **held-out site** (train on
  two sites, test on the third) for the robustness table.
- Later (optional, needs application): BraTS for a pathological test set.

## 3. Baselines (all trained by us, same splits, 3 seeds)

1. **U-Net** (plain, the field's workhorse)
2. **NAFNet-width32** (restoration baseline; continuity with BlueNeg skills)
3. **Restormer** (transformer baseline)
4. **pix2pix-style conditional GAN** (the classic synthesis baseline) —
   optional if time is tight; the first three are the core table.
5. **SynDiff** (added 2026-11-30, user-approved): reproduced from the
   authors' public code as the synthesis-specific reference point on Task 1 —
   restoration backbones alone would draw justified reviewer fire. (Caveat
   for cross-paper comparisons: SynDiff's published IXI split is tiny —
   40 subjects — so its literature numbers are not comparable to our
   ~580-subject protocol; we re-run it on our splits.)
Published reference points from the literature (ResViT etc.) are cited, not
reproduced.

## 4. Proposed method (v1, keep it small)

NAFNet backbone, three modifications:
- **Multi-contrast input with per-contrast reliability tokens:** each input
  contrast is concatenated with a constant map carrying its reliability
  scalar (1 = clean, 0 = missing, in-between = degraded with known severity).
- **Corruption augmentation curriculum:** during training, randomly drop a
  contrast (→ missing) or degrade one (noise / ghosting / bias field at
  random severity) and set its reliability accordingly — the model learns to
  lean on whichever channels are trustworthy. **Simulation stack (locked
  2026-11-30): TorchIO `RandomMotion` (k-space motion) / `RandomGhosting` /
  `RandomBiasField` + MONAI `RandRicianNoise`.** Methods section must state
  honestly that IXI provides reconstructed magnitude images only, so Rician
  noise is the community-accepted magnitude-domain approximation, not true
  k-space noise simulation.
- **Residual prediction of the target contrast** with an L1 + SSIM loss.
Ablations: (a) no reliability token (blind), (b) no corruption augmentation,
(c) reliability inferred by a small gating head instead of given — the
inferred variant is the headline configuration, (given = oracle ceiling).

## 5. Evaluation

- Metrics: PSNR / SSIM per target contrast, on the brain mask, test split;
  mean ± std over 3 seeds (the rigor signature).
- Tables: Task 1 (missing), Task 2 (corrupted at 3 severity levels),
  held-out-site robustness, ablation table.
- **Severity-graded curves:** performance vs corruption level, per artifact
  type — no colliding paper reports this for synthesis; it is part of the
  analysis contribution.
- **Downstream evaluation (added 2026-11-30, user-approved):** one fixed,
  pretrained tissue segmenter — **SynthSeg** (chosen by the user
  2026-11-30; contrast-agnostic by design, so it treats real and synthesized
  contrasts even-handedly); three input conditions (full real / missing /
  synthesized-or-restored); its anatomical labels grouped to GM/WM/CSF for
  Dice + volumetric concordance, on both the standard test split and the
  held-out-site split. (IXI is healthy-only, so tissue consistency is the
  analog of the tumor-Dice downstream setups in recent BraTS synthesis
  papers.)
- Failure analysis: worst-decile slices visualized; where does reliability
  conditioning help most (hypothesis: high corruption severity).

## 6. Timeline to arXiv (from GPU availability)

- Week 1: data pipeline + U-Net/NAFNet baselines on Task 1.
- Week 2: method v1 + Task 2 + ablations.
- Week 3: held-out-site runs, multi-seed completion, figures, writing.
- Target: arXiv ~3 weeks after the GPU starts; then the Yao Wang email (v2
  draft) goes out with this link either instead of or alongside BlueNeg.
- Hard gate: GPU access. GCP is the first track ($300 trial on the NYU
  account; us-central1 sold out for T4+L4 on 2026-11-30, us-east1/us-west1
  attempts in flight). NYU HPC (Greene/Torch) is a possible fallback pending
  an access test. Data download and CPU-side prep proceed meanwhile.

## 7. Risks

- IXI contrasts are same-session but not natively registered; if affine
  registration quality is poor on some subjects, exclude failures by a
  post-registration similarity check and report the exclusion count.
- IXI is healthy-only; claims must stay scoped to synthesis/restoration
  quality, not diagnostic utility.
- Cross-contrast synthesis is an established field (must-cite: ResViT,
  synthesizer/multi-contrast GAN lines) — our novelty is the corrupted-input
  + reliability-conditioning setting and the subject/site-split rigor, not
  synthesis itself. The intro must say this plainly.
- **Biggest novelty risk (from the 2026-11-30 scan):** a reviewer reframes
  the paper as "CACR-Net-style confidence weighting + TorchIO corruption
  augmentation" and/or the inferred-reliability head collapses into a
  trivial corruption detector. Defenses: the (a)/(b) ablations isolate the
  conditioning's added value over augmentation alone; the oracle–inferred
  gap is reported as a finding either way; severity-graded curves (above)
  are unreported by every colliding paper for synthesis.
