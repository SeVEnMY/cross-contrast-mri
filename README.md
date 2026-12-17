# Cross-Contrast MRI Synthesis When One Source Contrast Is Corrupted

Research code, result files and paper draft. Two source contrasts of IXI (T1, T2, PD)
predict the third; one source is corrupted (Rician noise, bias field, ghosting, in-plane
motion, through-plane misalignment) or dropped. We compare networks that are blind to the
source's reliability, given it (oracle) or estimate it, and decompose the problem into four
steps:

- **Detect:** leave-one-source-out (LOSO) disagreement of a blind network flags a conflict.
- **Quantify:** a per-pixel Laplace scale, calibrated on clean data, gives calibrated error.
- **Resolve:** a misaligned source cannot be identified from the input; one anchor bit from
  the protocol (which source lies on the target grid) is needed and suffices.
- **Correct:** given the anchor, mutual-information slice re-selection under a confidence
  gate, fed to a 2.5D anchor network.

## Status

The paper in `paper/` (IEEE TMI format, 10 pages) is the version submitted to IEEE
Transactions on Medical Imaging. *This work has been submitted to the IEEE for possible
publication. Copyright may be transferred without notice, after which this version may no
longer be accessible.*

All experiments reported in the paper use data v2. A follow-up pilot that is not part of
the paper (a learned slice matcher, `slice_match.py`, in place of mutual-information
re-selection) is recorded in `docs/EXPERIMENT_LOG.md` §16–16e.

## Where things are

- `docs/EXPERIMENT_LOG.md` — every experiment in order: code, runs, machines, archives
- `docs/PAPER_DATA.md` — the source file of every table, figure and number in the paper,
  and the open items before submission
- `scripts/check_paper_numbers.py` — checks the paper's numbers against `results/`
  (report: `results/paper_number_check.txt`)
- `TRAINING.md` — environment, training recipe, metric conventions
- `DESIGN.md` — original design document (early framing; the paper supersedes it)
- `notes/` — data caveats and limitations, verified clinical statistics for the introduction
- `prep_slices_v2.py` — data v2 preprocessing (rigid PD->T1, same transform for T2)
- `corruptions.py`, `data.py`, `context.py`, `models.py`, `reliability.py` — corruption
  models, datasets and metric mask, 2.5D context, networks
- `train*.py`, `finetune_*.py`, `eval_*.py`, `calib_analysis.py` — training and evaluation
- `scripts/` — run chains (`run_v2.sh`, `run_seeds12.sh`, `run_seed1_hyb.sh`, ...), hybrid
  gate (`mi_margin.py`, `fit_reselect_gate.py`), census, figures data, checks
- `configs/` — one YAML per trained network
- `results/v2/`, `results/data_qc/` — result text files used by the paper;
  `results/v1_archive/` — superseded data-v1 validation results
- `paper/` — `main.tex`, `refs.bib`, TMI template files, figures and their drawing code

Checkpoints, per-item outputs and the slice data are not in the repository; they are kept
in private storage, and `docs/EXPERIMENT_LOG.md` lists each archive with its SHA-256.

## License

Code: MIT (see `LICENSE`). Data: IXI is licensed CC BY-SA 3.0 by its providers. The
repository contains no IXI volumes or slice data; two paper figures
(`paper/figures/fig_pipeline.pdf`, `fig_examples.pdf`) show crops of one IXI subject
(IXI055).
