# Caveats & Limitations — paper-writing checklist

Collected 2026-11-30 (user asked to record all of these for the paper).
At writing time: every item in §A goes into the Data/Methods text with its
exact numbers; every item in §C goes into Limitations. DESIGN.md holds the
design rationale; this file is the disclosure checklist.

## A. Data caveats (state in Data / Methods)

1. **Archive truncation.** The three IXI tar archives as downloaded are
   truncated at the tail (missing end-of-archive blocks), which explains why
   their MD5s do not match the reference MD5s recorded from TorchIO. All
   1,734 retained NIfTI files pass gzip CRC individually. The last subject
   in each archive, **IXI662 (Guys), is corrupt in all three contrasts and
   was excluded**; its files are quarantined under `data/raw/corrupt/`.
2. **T1-only subjects in the source dataset.** IXI116, IXI182, IXI309 and
   IXI500 ship in IXI with T1 only (no T2/PD exists for them); they never
   enter the three-contrast pipeline. This is a property of the dataset,
   not of our processing.
3. **Cohort flow (report verbatim):** 580 subjects with T1 → **576 with all
   three contrasts** (T1/T2/PD) → N after QC (projected 576; see item 4).
4. **Exclusion rule and why.** Subjects are excluded only for catastrophic
   registration/alignment failure, operationalized as masked T1–T2 mutual
   information (NMI) < 0.03 (census over all 576 subjects: observed minimum
   0.039; site medians 0.12–0.18; projected exclusions 0). A Pearson
   correlation threshold was considered and rejected: a census showed
   corr < 0.3 would exclude 161/576 subjects (28%) in a site-biased manner
   (49% of Guys vs 3% of HH, 0% of IOP), i.e. it measures scanner/contrast
   properties rather than alignment failure. (Full census:
   `splits/census_identity.json`.)
5. **Registration guard.** T2/PD are affine-registered to T1
   (multi-resolution SimpleITK), but a do-no-harm guard keeps, per contrast,
   whichever resample (registered vs header-aligned identity) has higher
   masked NMI against T1. IXI headers are already well aligned, so the guard
   selects identity for most contrasts; per-subject choices and QC values
   are logged in `splits/qc.json`.
6. **Brain mask description.** The mask is a percentile-threshold +
   morphology mask on T1 — not an Otsu threshold. It is used for
   normalization statistics, QC, and metric masking only. Methods text must
   describe it as such.
7. **Split files provenance.** Final splits (`splits/train|val|test.txt`,
   `splits/test_heldout_site_IOP.txt`, `splits/excluded.json`,
   `splits/qc.json`) are written by the completed preprocessing run; the
   5-subject smoke-test versions that existed during development were
   superseded and must not be cited.

## B. Methods-description accuracies

8. **Rician noise is an approximation.** IXI provides reconstructed
   magnitude images only (no raw k-space). Rician noise is therefore applied
   in the magnitude domain (MONAI `RandRicianNoise`), the community-accepted
   approximation — the paper must not claim true k-space noise simulation.
   Motion, by contrast, is simulated in the Fourier domain (TorchIO
   `RandomMotion`), and ghosting/bias field via TorchIO
   `RandomGhosting` / `RandomBiasField`.
9. **Cross-paper number comparability.** SynDiff's published IXI split uses
   40 subjects; its literature numbers are not comparable to our 576-subject
   protocol. We re-run SynDiff on our splits; any table quoting literature
   numbers must carry this caveat.

## C. Limitations (state in Discussion)

10. **Healthy volunteers only.** IXI contains no pathology; claims are
    scoped to synthesis/restoration quality and tissue-segmentation
    consistency (SynthSeg), not diagnostic utility.
11. **No FLAIR.** IXI offers T1/T2/PD only; FLAIR — arguably the most
    clinically important target contrast — is not evaluated. Target
    contrasts rotate among T1/T2/PD.
12. **Simulated, not real, corruption.** All degradations are simulated.
    Generalization to real motion/noise/bias corruption is plausible but
    unverified; a real-artifact validation set is future work.
13. **2D slices.** The models operate on axial 2D slices (middle 60% of each
    volume); through-plane context is not modeled (a 2.5D variant is a
    possible extension).
14. **Single dataset.** All results are on IXI (three London sites, three
    scanners). The held-out-site split probes scanner/site shift within this
    dataset only; cross-dataset generalization (e.g. BraTS) is future work.
