# Raw run files (v2)

Evaluation JSONs and logs copied from the run archives on the RunPod network
volume `ccmri-v2-archive` on 2026-12-10, so that the numbers in the paper that
had no source in the repo can be checked (`scripts/check_paper_numbers.py`).
No checkpoints, no NPZ arrays and no image data are included.

| Folder | Archive (sha256 prefix) | What it holds |
|---|---|---|
| `pod1_v2/` | `pod1_v2.tar` (faf78eb1973216c5) | seeds 1-2: Task 2b eval and counterfactual-reliability JSONs, gating val/test, uncertainty and registration-residual fine-tunes; Task 1 U-Net/NAFNet clean scores |
| `pod2_v2/` | `pod2_v2.tar` (143642ab814b3e86) | seed 0: Task 2b blind/oracle/inferred eval, counterfactual reliability, designation, gating val/test, anchor fine-tune, 2.5D context (`ctx_*_seed0.json`), registration residual, uncertainty and calibration; Restormer Task 1; `train.log` of a25 seed 0; `v2_s0.log` |
| `pod3_v2/` | `pod3_v2.tar` (c735fa4bd4c47126) | Restormer gating val/test |
| `seed1hyb/` | `seed1hyb_v2.tar` (b4fa1fdc4a74c17c) | seed-1 hybrid JSON; `train.log` of a25 seed 1 |
| `lsm_seeds/` | `lsm_seeds_v2.tar` (added 2026-12-23) | train logs of slice matcher seeds 1 and 2 |
| `aginet/` | `aginet_v2.tar` (0e2186bef8cb6178, added 2026-12-24) | validation curve of the blind AGI-Net, copied from its train log |
| `regresmeta_v2/` | `regresmeta_v2.tar` (90c7677631d09f2c, added 2026-12-15) | told-slab-thickness registration-residual fine-tune: eval JSON, `train.log`, run log; `MANIFEST.txt` (best.pt stays in the archive) |

`lsm_seeds/` and `aginet/` have no manifest here. Each `MANIFEST.txt` is the archive's own file list (sha256, size, path); every
copied file matches its entry. `seed1hyb_v2.tar` has no manifest; its two files
have sha256 `f52b48ff…94988` (`hybrid_gate2_seed1.json`) and `1589446c…f3380`
(`train.log`).

All PSNR values here are full precision. The text tables in `results/v2/` print
three decimals; where such a value ends in 5, the check script uses the
full-precision value from these files to decide the rounding.
