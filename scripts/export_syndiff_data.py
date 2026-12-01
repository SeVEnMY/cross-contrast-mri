"""Export our IXI slices in SynDiff's expected input format.

SynDiff (icon-lab/SynDiff, commit fff3d84) loads, per contrast pair,
MATLAB v7.3 (HDF5) files ``<input_path>/data_<phase>_<CONTRAST>.mat``
with a single variable ``data_fs`` holding [0, 1] images; its loader
(``dataset.LoadDataSet``) transposes the stored array with (0, 2, 1),
normalizes [0, 1] -> [-1, 1], and zero-pads to 256x256 (ours already
are). To land our slices in the loader's hands unflipped, we store each
slice transposed: ``stored = stack.transpose(0, 2, 1)``. A round-trip
check through their own loader runs at the end of the export (pass
``--syndiff-dir``) and asserts exact equality with the source slices.

Value mapping: our slices are z-scored with the eval window [-4, +4]
(TRAINING.md, data_range 8.0); SynDiff expects [0, 1], so
``v = clip((z + 4) / 8, 0, 1)``.

The same slice indices are exported for both contrasts of the pair
(aligned pairs, as in SynDiff's own IXI prep); training itself is
unpaired/cycle-consistent. Splits are ours: train subjects from
splits/train.txt (optionally capped to the first ``--max-train-slices``
slices in split order), val subjects from splits/val.txt (first
``--val-subjects`` subjects, capped at ``--max-val-slices``).

Usage (on the pod, from the project root):
    python scripts/export_syndiff_data.py \
        --out-dir external/syndiff_data/T1_T2 \
        --contrast1 T1 --contrast2 T2 \
        --max-train-slices 2000 --val-subjects 3 --max-val-slices 128 \
        --syndiff-dir external/SynDiff
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEY = {"T1": "t1", "T2": "t2", "PD": "pd"}


def collect(slices_dir, subjects, max_slices):
    """Load (subject-order, slice-order) stacks for all 3 contrasts."""
    stacks = {c: [] for c in KEY.values()}
    n = 0
    used = []
    for sid in subjects:
        with np.load(slices_dir / f"{sid}.npz") as d:
            arrs = {c: d[c] for c in KEY.values()}
        k = arrs["t1"].shape[0]
        if max_slices is not None and n + k > max_slices:
            k = max_slices - n
            if k <= 0:
                break
        for c in KEY.values():
            stacks[c].append(arrs[c][:k].astype(np.float32))
        n += k
        used.append(sid)
        if max_slices is not None and n >= max_slices:
            break
    return {c: np.concatenate(v, axis=0) for c, v in stacks.items()}, used


def to_unit(z):
    return np.clip((z + 4.0) / 8.0, 0.0, 1.0).astype(np.float32)


def write_mat(path, stack_z):
    data = to_unit(stack_z).transpose(0, 2, 1)  # loader transposes back
    with h5py.File(path, "w") as f:
        f.create_dataset("data_fs", data=data)
    print(f"wrote {path}: stored shape {data.shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--contrast1", default="T1")
    p.add_argument("--contrast2", default="T2")
    p.add_argument("--slices-dir", default=str(ROOT / "data" / "slices"))
    p.add_argument("--splits-dir", default=str(ROOT / "splits"))
    p.add_argument("--max-train-slices", type=int, default=None)
    p.add_argument("--val-subjects", type=int, default=3)
    p.add_argument("--max-val-slices", type=int, default=128)
    p.add_argument("--syndiff-dir", default=None,
                   help="if given, round-trip verify via SynDiff's loader")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    slices_dir = Path(args.slices_dir)
    splits_dir = Path(args.splits_dir)
    read = lambda name: [ln.strip() for ln in open(splits_dir / name)
                         if ln.strip()]
    train_subjects = read("train.txt")
    val_subjects = read("val.txt")[:args.val_subjects]

    train, used_train = collect(slices_dir, train_subjects,
                                args.max_train_slices)
    val, used_val = collect(slices_dir, val_subjects, args.max_val_slices)
    print(f"train: {len(used_train)} subjects, {train['t1'].shape[0]} slices")
    print(f"val:   {len(used_val)} subjects, {val['t1'].shape[0]} slices")

    for phase, stacks in (("train", train), ("val", val)):
        for contrast in (args.contrast1, args.contrast2):
            write_mat(out / f"data_{phase}_{contrast}.mat",
                      stacks[KEY[contrast]])

    if args.syndiff_dir:
        sys.path.insert(0, args.syndiff_dir)
        from dataset import LoadDataSet
        for contrast in (args.contrast1, args.contrast2):
            loaded = LoadDataSet(str(out / f"data_train_{contrast}.mat"))
            expect = to_unit(train[KEY[contrast]])
            got = (loaded[:, 0] + 1.0) / 2.0  # undo loader normalization
            assert got.shape == expect.shape, (got.shape, expect.shape)
            max_diff = np.abs(got - expect).max()
            print(f"round-trip {contrast}: shape {got.shape}, "
                  f"max|diff| {max_diff:.2e}")
            assert max_diff < 1e-6, "round-trip mismatch"
        print("round-trip verification PASSED")


if __name__ == "__main__":
    main()
