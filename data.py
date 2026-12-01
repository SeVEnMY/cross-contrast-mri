"""Data loading for cross-contrast synthesis.

Source data: per-subject ``data/slices/<subject>.npz`` produced by
``prep_slices.py`` — float16 stacks ``t1``/``t2``/``pd`` of shape
(n_slices, 256, 256), each volume z-scored inside its brain mask
(per-volume, per-contrast; see prep_slices.py ``norm``). Training and
metrics stay in that z-score space throughout (see TRAINING.md for the
metric conventions this implies).

A Task 1 sample: pick a slice, pick the target contrast uniformly from
{t1, t2, pd}; the input is the other two contrasts stacked as 2 channels,
the target is the held-out contrast (1 channel). Splits are subject-level
(splits/{train,val,test}.txt); slices from one subject never cross splits.

All split subjects are preloaded into RAM as float16 numpy arrays
(train split ~14 GB) so training is GPU-bound, not IO-bound.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

CONTRASTS = ("t1", "t2", "pd")


def read_split(path):
    return [ln.strip() for ln in open(path) if ln.strip()]


def brain_mask(slice_z, margin=0.3):
    """Approximate brain mask for one z-scored slice.

    prep_slices.py does not persist its 3D mask, so at eval time we
    re-derive a per-slice mask from the target contrast itself: in the
    z-scored volume the non-brain background is (to interpolation error) a
    constant equal to the corner value, so the mask is
    ``slice > corner_median + margin``. Validated on IXI002: mask fraction
    mean 0.48 (range 0.30-0.56) over the middle-60% slices, matching the
    expected brain cross-section. See TRAINING.md.
    """
    corners = np.concatenate([
        slice_z[:8, :8].ravel(), slice_z[:8, -8:].ravel(),
        slice_z[-8:, :8].ravel(), slice_z[-8:, -8:].ravel()])
    bg = np.median(corners)
    return slice_z > bg + margin


class _SliceStore:
    """Preloaded per-subject contrast stacks with a flat slice index."""

    def __init__(self, slices_dir, subjects):
        self.subjects = list(subjects)
        self.stacks = []          # per subject: float16 array (3, n, 256, 256)
        self.index = []           # (subject_idx, slice_idx)
        for sid in self.subjects:
            with np.load(f"{slices_dir}/{sid}.npz") as d:
                stack = np.stack([d[c] for c in CONTRASTS], axis=0)
            self.stacks.append(stack)
            self.index.extend((len(self.stacks) - 1, i)
                              for i in range(stack.shape[1]))

    def __len__(self):
        return len(self.index)

    def slice_contrasts(self, flat_idx):
        """Return the (3, 256, 256) float32 contrast stack for a flat index."""
        s, i = self.index[flat_idx]
        return self.stacks[s][:, i].astype(np.float32)


class TrainSliceDataset(Dataset):
    """Random-target Task 1 samples with horizontal-flip augmentation.

    The target draw and flip for an item are seeded by (seed, epoch, idx),
    so they are reproducible and independent of DataLoader worker
    assignment. Call ``set_epoch`` before each epoch's iteration.
    """

    def __init__(self, slices_dir, subjects, seed=0):
        self.store = _SliceStore(slices_dir, subjects)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.store)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, idx):
        rng = np.random.default_rng(
            self.seed * 1000003 + self.epoch * 100003 + idx)
        stack = self.store.slice_contrasts(idx)          # (3, H, W) float32
        target = int(rng.integers(0, 3))
        if rng.random() < 0.5:
            stack = stack[:, :, ::-1]
        src = [c for c in range(3) if c != target]
        x = torch.from_numpy(np.ascontiguousarray(stack[src]))
        y = torch.from_numpy(np.ascontiguousarray(stack[target:target + 1]))
        return x, y, target


class ValSliceDataset(Dataset):
    """Deterministic evaluation set: every slice x every target contrast."""

    def __init__(self, slices_dir, subjects):
        self.store = _SliceStore(slices_dir, subjects)
        self.items = [(i, t) for i in range(len(self.store)) for t in range(3)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        i, target = self.items[j]
        stack = self.store.slice_contrasts(i)
        src = [c for c in range(3) if c != target]
        x = torch.from_numpy(np.ascontiguousarray(stack[src]))
        y = torch.from_numpy(np.ascontiguousarray(stack[target:target + 1]))
        mask = brain_mask(stack[target])
        # channel dim is required: a bare (H, W) mask broadcasts against a
        # (B, 1, H, W) prediction as (1, B, H, W) and silently corrupts
        # every masked metric (caught in the first smoke run, 2026-12-01)
        return x, y, target, torch.from_numpy(mask)[None]
