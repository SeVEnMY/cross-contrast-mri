# Data v1 results (superseded)

Validation-split results obtained on the v1 stacks (prep_slices.py), kept for the record
after the switch to data v2 (prep_slices_v2.py, 2026-12-05 04:00 UTC). Not comparable to
v2 numbers: at the same epoch the v2 runs score about +2 dB PSNR on every target, from the
corrected T1 / PD-T2 alignment alone.

- diag_ctx_val.txt: scripts/diag_ctx.py on the v1 eval_ctx validation run (2.5D anchor,
  2.5D blind, 2D anchor from scratch, fine-tuned anchor, MI reselection, gated MI).
- gating_val.json: v1 LOSO gating fit on validation (tau 0.3377).
- train_ctx*_epochs.log: per-epoch validation lines of the three v1 context runs.

The full ctx_val_seed0.json/.npz, the interrupted test evaluation and every v1 checkpoint
stay on the pods under runs_v1/ (pod 2) and runs_v1/ (pod 1).
