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
import os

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


def stack_npy(slices_dir, sid):
    """Write a subject's stack as one .npy file, which _SliceStore maps instead of loading:
    for containers with less memory than the 14 GB of training slices."""
    with np.load(f"{slices_dir}/{sid}.npz") as d:
        np.save(f"{slices_dir}/{sid}.npy", np.stack([d[c] for c in CONTRASTS], axis=0))


class _SliceStore:
    """Preloaded per-subject contrast stacks with a flat slice index."""

    def __init__(self, slices_dir, subjects):
        self.subjects = list(subjects)
        self.stacks = []          # per subject: float16 array (3, n, 256, 256)
        self.index = []           # (subject_idx, slice_idx)
        for sid in self.subjects:
            flat = f"{slices_dir}/{sid}.npy"      # written by stack_npy: same values, mapped
            if os.path.exists(flat):
                stack = np.asarray(np.load(flat, mmap_mode="r"))
            else:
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

    def neighbor(self, flat_idx, contrast, offset):
        """One contrast of the slice ``offset`` positions away in the same
        subject, or None if that position is outside the stored stack."""
        s, i = self.index[flat_idx]
        j = i + offset
        if 0 <= j < self.stacks[s].shape[1]:
            return self.stacks[s][contrast, j].astype(np.float32)
        return None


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


# --------------------------------------------------------------------------
# Task 2 — one source contrast corrupted (or dropped); see corruptions.py
# --------------------------------------------------------------------------
from corruptions import (ARTIFACTS, LEVELS, corrupt,  # noqa: E402
                         reliability_from_severity)

EVAL_SEED = 20261201  # fixes every evaluation corruption draw

# Through-plane misalignment (added 2026-12-02, "Task 2b"): the affected
# source is replaced by the same contrast from a neighbouring slice of the
# same subject, 1 / 2 / 3 slices away for mild / moderate / severe. It
# models residual inter-scan misregistration along the slice axis. Unlike
# the four image-level artifacts it is NOT identifiable from the inputs:
# each source is a genuine clean slice (no resampling, no interpolation
# trace), so when the two sources disagree nothing says which one matches
# the target. Only side information (the reliability input) can.
MISALIGN = "misalign"
MISALIGN_MAX_SLICES = 3
TASK2_ARTIFACTS = ARTIFACTS + (MISALIGN,)  # indices of the first four are
#                                            fixed: they seed eval draws


def misalign_offset(severity):
    """Slice offset for a severity in (0, 1]: 1, 2 or 3."""
    return max(1, int(np.ceil(severity * MISALIGN_MAX_SLICES - 1e-9)))


def misaligned_source(store, flat_idx, contrast, severity, sign):
    """(neighbour slice, effective severity). Falls back to the opposite
    direction at the edge of the stored stack."""
    k = misalign_offset(severity)
    for sg in (sign, -sign):
        nb = store.neighbor(flat_idx, contrast, sg * k)
        if nb is not None:
            return nb, k / MISALIGN_MAX_SLICES
    raise ValueError("stack shorter than the misalignment offset")
MASK_PROTOCOLS = ("head", "head_fov")


def support_box(slice_z):
    """Bounding box of a slice's foreground: its imaged extent in-plane."""
    fg = brain_mask(slice_z)
    box = np.zeros_like(fg)
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    if len(rows):
        box[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
    return box


def metric_mask(stack, target, protocol="head_fov"):
    """Metric mask for one (3, H, W) clean contrast stack.

    - ``head``      the Task 1 protocol: target foreground (brain_mask). It
                    is a head-foreground mask (scalp, face, neck included),
                    and for a T1 target ~20% of it lies where T2/PD were
                    never imaged (their slab is smaller than T1's), i.e.
                    where no source signal exists.
    - ``head_fov``  target foreground restricted to the field of view
                    common to all three contrasts (intersection of the
                    per-contrast foreground bounding boxes). Still
                    head-foreground, not skull-stripped.
    """
    mask = brain_mask(stack[target])
    if protocol == "head":
        return mask
    if protocol != "head_fov":
        raise ValueError(protocol)
    for c in range(3):
        mask = mask & support_box(stack[c])
    return mask


class Task2TrainDataset(Dataset):
    """Task 1 sampling plus an online degradation of one source contrast.

    Per item (seeded by (seed, epoch, idx), so reproducible and independent
    of worker assignment): with probability ``p_clean`` both sources stay
    clean; with ``p_drop`` one source is dropped (zero-filled, reliability
    0); otherwise one source gets one artifact family at a severity drawn
    uniformly from [min_severity, 1]. Returns ``x`` (2, H, W), ``y``
    (1, H, W), ``target`` and the true per-source reliability ``r`` (2,).
    """

    def __init__(self, slices_dir, subjects, seed=0, p_clean=0.2,
                 p_drop=0.15, min_severity=0.05, artifacts=ARTIFACTS):
        self.store = _SliceStore(slices_dir, subjects)
        self.seed = seed
        self.epoch = 0
        self.p_clean = p_clean
        self.p_drop = p_drop
        self.min_severity = min_severity
        self.artifacts = tuple(artifacts)

    def __len__(self):
        return len(self.store)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        stack = self.store.slice_contrasts(idx)
        target = int(rng.integers(0, 3))
        flipped = rng.random() < 0.5
        if flipped:
            stack = stack[:, :, ::-1]
        src = [c for c in range(3) if c != target]
        x = np.ascontiguousarray(stack[src])
        y = np.ascontiguousarray(stack[target:target + 1])
        r = np.ones(2, dtype=np.float32)
        u = rng.random()
        k = int(rng.integers(0, 2))
        if u < self.p_clean:
            pass
        elif u < self.p_clean + self.p_drop:
            x[k] = 0.0
            r[k] = 0.0
        else:
            art = self.artifacts[int(rng.integers(0, len(self.artifacts)))]
            sev = float(rng.uniform(self.min_severity, 1.0))
            if art == MISALIGN:
                sign = 1 if rng.random() < 0.5 else -1
                nb, sev = misaligned_source(self.store, idx, src[k], sev, sign)
                x[k] = nb[:, ::-1] if flipped else nb
            else:
                x[k] = corrupt(x[k], art, sev, rng)
            r[k] = reliability_from_severity(sev)
        return (torch.from_numpy(x), torch.from_numpy(y), target,
                torch.from_numpy(r))


class Task2EvalDataset(Dataset):
    """Deterministic Task 2 evaluation set: every slice x every target.

    ``condition``:
      - ``"clean"``                both sources clean
      - ``"mixed"``                per item, a fixed pseudo-random artifact
                                   family and one of the three levels
                                   (the per-epoch validation condition)
      - ``(artifact, severity)``   that artifact at that severity
                                   (``"misalign"``: a neighbouring slice)
    ``action``: ``"keep"`` feeds the corrupted source; ``"drop"`` zero-fills
    it instead (reliability 0) — the discard arm of the threshold analysis.

    Which source is affected depends only on (slice, target), so every
    condition and both actions degrade the same source of the same item,
    and every model sees identical corruptions.
    """

    def __init__(self, slices_dir=None, subjects=None, condition="clean",
                 action="keep", store=None, limit_items=None,
                 mask_protocol="head_fov", artifacts=ARTIFACTS):
        assert mask_protocol in MASK_PROTOCOLS, mask_protocol
        self.mask_protocol = mask_protocol
        # families the "mixed" condition draws from; the default (the four
        # image-level artifacts) keeps the original mixed condition intact
        self.artifacts = tuple(artifacts)
        self.store = store if store is not None \
            else _SliceStore(slices_dir, subjects)
        self.condition = condition
        self.action = action
        items = [(i, t) for i in range(len(self.store)) for t in range(3)]
        if limit_items and limit_items < len(items):
            step = len(items) // limit_items
            items = items[::step][:limit_items]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        i, target = self.items[j]
        stack = self.store.slice_contrasts(i)
        src = [c for c in range(3) if c != target]
        x = np.ascontiguousarray(stack[src])
        y = np.ascontiguousarray(stack[target:target + 1])
        mask = metric_mask(stack, target, self.mask_protocol)
        r = np.ones(2, dtype=np.float32)
        pick = np.random.default_rng([EVAL_SEED, i, target])
        k = int(pick.integers(0, 2))
        mixed_art = int(pick.integers(0, len(self.artifacts)))
        mixed_lvl = int(pick.integers(0, len(LEVELS)))
        if self.condition != "clean":
            if self.condition == "mixed":
                art, sev = self.artifacts[mixed_art], LEVELS[mixed_lvl][1]
            else:
                art, sev = self.condition
            if self.action == "drop":
                x[k] = 0.0
                r[k] = 0.0
            else:
                rng = np.random.default_rng(
                    [EVAL_SEED, i, target, TASK2_ARTIFACTS.index(art),
                     int(round(sev * 1000))])
                if art == MISALIGN:
                    sign = 1 if rng.random() < 0.5 else -1
                    x[k], sev = misaligned_source(self.store, i, src[k],
                                                  sev, sign)
                else:
                    x[k] = corrupt(x[k], art, sev, rng)
                r[k] = reliability_from_severity(sev)
        return (torch.from_numpy(x), torch.from_numpy(y), target,
                torch.from_numpy(mask)[None], torch.from_numpy(r))
