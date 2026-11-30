# Restoring the Missing Contrast

**Reliability-conditioned cross-contrast reconstruction for multi-contrast MRI.**

Work in progress — research code and benchmark for a paper in preparation.

## Problem setting

In clinical multi-contrast MRI, the contrast you need is often not the
contrast you have:

- **Task 1 — Missing-contrast synthesis.** One target contrast (T1, T2 or PD)
  was never acquired; synthesize it from the contrasts that were.
- **Task 2 — Corrupted-contrast restoration.** Same synthesis task, except
  one of the *source* contrasts was acquired but degraded (motion, ghosting,
  bias field, Rician noise). A corrupted source is partially reliable:
  discarding it wastes information, trusting it poisons the synthesis.

Each source contrast is conditioned on a per-contrast **reliability** signal.
We compare blind (no reliability), inferred-reliability, and
oracle-reliability variants; the oracle–inferred gap is itself a reported
result, as are severity-graded performance curves (how bad a source can get
before it should be dropped).

## Benchmark

- **Data:** IXI dataset (576 subjects with T1/T2/PD, three London sites),
  CC BY-SA 3.0, from Imperial College London. Data is *not* in this repo.
- **Splits:** subject-level 70/10/20 stratified by site, plus a held-out-site
  (IOP) test split. 3 seeds for all reported numbers.
- **Baselines (same splits, self-trained):** U-Net, NAFNet, Restormer, plus
  SynDiff reproduced on our splits as a Task-1 reference.
- **Corruptions:** TorchIO `RandomMotion` / `RandomGhosting` /
  `RandomBiasField`, MONAI `RandRicianNoise` (magnitude-domain
  approximation — IXI has no raw k-space).
- **Downstream evaluation:** SynthSeg segmentation consistency (GM/WM/CSF
  Dice + volumetric concordance) on real vs synthesized/restored contrasts.

## Layout

- `DESIGN.md` — full experimental design, literature positioning, decisions
- `prep_slices.py` — IXI preprocessing: affine registration to T1 with a
  do-no-harm NMI guard, slice extraction, per-subject QC
- `splits/` — subject splits, QC records, alignment census
- `notes/intro-stats.md` — verified clinical statistics for the introduction
- `notes/caveats-and-limitations.md` — data/methods caveats and limitations
  recorded for the paper

## Status

Preprocessing is being finalized; the splits currently in `splits/` are
preliminary (smoke-test stage) and will be replaced by the full-cohort
versions. Training code lands next.

## License

Code: MIT (see `LICENSE`). Data: IXI is licensed CC BY-SA 3.0 by its
providers; this repository contains no IXI images.
