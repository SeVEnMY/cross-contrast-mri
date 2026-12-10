# Caveats & Limitations — paper-writing checklist

Collected 2026-11-30 (user asked to record all of these for the paper).
At writing time: every item in §A goes into the Data/Methods text with its
exact numbers; every item in §C goes into Limitations. DESIGN.md holds the
design rationale; this file is the disclosure checklist.

## A. Data caveats (state in Data / Methods)

1. **Archive integrity (resolved).** Our first local download of the three
   IXI tar archives was truncated at the tail (missing end-of-archive
   blocks), which explained the initial MD5 mismatches vs the TorchIO
   reference MD5s and corrupted the last subject, IXI662, in all three
   contrasts. The archives were re-downloaded (RunPod pod, 2026-11-30) and
   verified byte-identical to the TorchIO references (T1
   `34901a0593b41dd19c1a1f746eac2d58`, T2 `e3140d78730ecdd32ba92da48c0a9aaa`,
   PD `88ecd9d1fa33cb4a2278183b42ffd749`); IXI662 passes gzip CRC in all
   three contrasts and **is included**. All preprocessing for the paper
   uses these verified canonical archives. (The truncated local copies and
   the quarantined IXI662 files under `data/raw/corrupt/` are leftovers of
   the first download only — do not cite them as the data source.)
2. **T1-only subjects in the source dataset.** IXI116, IXI182, IXI309 and
   IXI500 ship in IXI with T1 only (no T2/PD exists for them); they never
   enter the three-contrast pipeline. This is a property of the dataset,
   not of our processing.
3. **Cohort flow (report verbatim):** 581 subjects with T1 → **577 with all
   three contrasts** (T1/T2/PD) → **577 after QC** (0 excluded; see item 4).
   Splits: 403 train / 58 val / 116 test; held-out-site (IOP) test: 73.
   By site: Guys 319, HH 185, IOP 73. Slices: 51,675 per contrast.
4. **Exclusion rule and why.** Subjects are excluded only for catastrophic
   registration/alignment failure, operationalized as masked T1–T2 mutual
   information (NMI) < 0.03. The threshold was set from a census over the
   initial 576-subject cohort (identity-alignment NMI minimum 0.039; site
   medians 0.12–0.18). In the final 577-subject run, **0 subjects were
   excluded** (final post-guard NMI minimum 0.0487, median 0.1307). A Pearson
   correlation threshold was considered and rejected: the census showed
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
   `splits/qc.json`) come from the completed preprocessing run on the
   RunPod pod (2026-11-30; 10 sharded workers running the validated
   pipeline, fragments merged with the identical split algorithm/seed);
   `qc.json` covers all 577 subjects. The 5-subject smoke-test versions
   and the partial local run that existed during development were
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
   40 subjects; its literature numbers are not comparable to our 577-subject
   protocol. We re-run SynDiff on our splits; any table quoting literature
   numbers must carry this caveat.

9a. **Motion simulation is an in-plane approximation.** Task 2 motion is
    simulated per 2D slice (k-space lines assembled from rigidly moved
    copies of the slice: in-plane rotation + translation). Through-plane
    motion and 3D rotation are not modelled, and the simulation is our own
    implementation of the TorchIO `RandomMotion` idea, not a call to
    TorchIO. Ghosting / bias field / Rician follow the TorchIO / MONAI
    models but are likewise re-implemented (`corruptions.py`). Item 8's
    wording ("TorchIO `RandomMotion`") must be adjusted accordingly.
9b. **Corrupted inputs are not re-normalized.** A corrupted source keeps
    the z-score parameters of its clean volume; a real corrupted scan
    would be normalized from its own statistics.
9c. **Task 2 models receive the target contrast as an input code**; Task 1
    baselines do not (see TRAINING.md, Task 2).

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
13. **2D slices.** The models operate on sagittal 2D slices (the first array
    axis of the T1 volume; middle 60% of each volume). Through-plane context
    is modeled only by the 2.5D networks (7 slices per source).
14. **Single dataset.** All results are on IXI (three London sites, three
    scanners). The held-out-site split probes scanner/site shift within this
    dataset only; cross-dataset generalization (e.g. BraTS) is future work.
