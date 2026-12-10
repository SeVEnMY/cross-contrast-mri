"""Through-plane context ("2.5D") inputs for Task 2b, with the anchor code.

Each source contributes a window of 2W+1 slices centred on the slice it
was acquired at. A misaligned source's window is therefore centred on the
wrong slice (i + s*k), but with W >= MISALIGN_MAX_SLICES it still contains
the right one. Given the anchor code (which source defines the target
grid) the network can look for the matching slice instead of only
discounting the misaligned source. Without it (blind), which of the two
windows sits on the target grid stays ambiguous, exactly as in 2D: the
context makes the failure correctable, the anchor makes it identifiable.

The centre slices are bit-identical to the 2D datasets (same random
stream, same corruption call on the same flipped slice), so W = 0
reproduces the Task 2b / anchor inputs exactly and 2D models can be
evaluated on the centre channels of the same items (``centre_channels``).

Corrupted source: every slice of its window carries the artifact (a series
is corrupted as a whole). The centre slice is corrupted exactly as in 2D;
the other slices get their own draws (independent rician noise, ghosting
and motion per slice), except the bias field, which is shared across the
window (smooth along z). A dropped source is zero over its whole window.
Window positions outside the stored stack repeat the edge slice.
"""
import copy

import numpy as np
import torch

from corruptions import LEVELS, corrupt, reliability_from_severity
from data import (EVAL_SEED, MISALIGN, MISALIGN_MAX_SLICES, TASK2_ARTIFACTS,
                  Task2EvalDataset, Task2TrainDataset, metric_mask,
                  misalign_offset)


def centre_channels(W):
    """Channel indices of the two centre slices in a (2(2W+1), H, W) input."""
    return [W, 3 * W + 1]


def sub_window(x, W, Wm):
    """Channels of a narrower window (half-width Wm <= W) from a batch
    (B, 2(2W+1), H, W) input, keeping the per-source layout."""
    if Wm == W:
        return x
    assert 0 <= Wm < W, (Wm, W)
    n = 2 * W + 1
    idx = [s * n + W + d for s in range(2) for d in range(-Wm, Wm + 1)]
    return x[:, idx]


def misalign_shift(store, flat_idx, contrast, severity, sign):
    """Signed slice shift that data.misaligned_source uses (same edge
    fallback) and the effective severity."""
    k = misalign_offset(severity)
    for sg in (sign, -sign):
        if store.neighbor(flat_idx, contrast, sg * k) is not None:
            return sg * k, k / MISALIGN_MAX_SLICES
    raise ValueError("stack shorter than the misalignment offset")


def window(store, flat_idx, contrast, shift, W):
    """(2W+1, H, W) float32: slices i+shift-W .. i+shift+W of one contrast,
    clamped to the stored stack (edge slices repeated)."""
    s, i = store.index[flat_idx]
    n = store.stacks[s].shape[1]
    js = np.clip(np.arange(i + shift - W, i + shift + W + 1), 0, n - 1)
    return store.stacks[s][contrast, js].astype(np.float32)


FRAC = "misalign_frac"   # eval-only condition: (FRAC, offset in slices)


def frac_shift(store, flat_idx, offset, sign):
    """Signed non-integer shift whose centre stays inside the stack
    (flips the sign at the stack edge, like misalign_shift)."""
    s, i = store.index[flat_idx]
    n = store.stacks[s].shape[1]
    for sg in (sign, -sign):
        if 0 <= i + sg * offset <= n - 1:
            return sg * offset
    raise ValueError("stack shorter than the offset")


def window_frac(store, flat_idx, contrast, shift, W):
    """Like ``window`` for a non-integer shift: each position is the linear
    interpolation of its two neighbouring slices (partial volume)."""
    s, i = store.index[flat_idx]
    n = store.stacks[s].shape[1]
    pos = np.clip(i + shift + np.arange(-W, W + 1), 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    f = (pos - lo).astype(np.float32)[:, None, None]
    st = store.stacks[s][contrast]
    return (1 - f) * st[lo].astype(np.float32) + f * st[hi].astype(np.float32)


def corrupt_window(win, W, art, sev, rng, base, seed_W=None):
    """Corrupt every slice of one source's window. The centre is corrupted
    with ``rng`` exactly as the 2D datasets do; the neighbours with their
    own generators seeded from ``base`` (bias: a copy of the centre's
    generator state, i.e. the same field). ``seed_W`` (default W) sets the
    seed offset of the neighbours: a wider window with seed_W = 3 gives its
    central 7 slices exactly the draws of a W = 3 window, and the extra
    slices seeds of their own."""
    sw = W if seed_W is None else int(seed_W)
    state = copy.deepcopy(rng.bit_generator.state)
    out = np.empty_like(win)
    out[W] = corrupt(win[W], art, sev, rng)
    for d in range(-W, W + 1):
        if d == 0:
            continue
        if art == "bias":
            g = np.random.default_rng()
            g.bit_generator.state = copy.deepcopy(state)
        else:
            g = np.random.default_rng([*base, 1000 + d + sw])
        out[W + d] = corrupt(win[W + d], art, sev, g)
    return out


class ContextTrainDataset(Task2TrainDataset):
    """Anchor sampling (finetune_anchor.AnchorTrainDataset: the Task 2b
    random stream, misalignment only on the non-anchor source, a drop never
    removes the anchor, the anchor of other items from its own stream) with
    a (2(2W+1), H, W) context input. Returns (x, y, target, code); ``code``
    is the one-hot anchor (zeros with ``no_anchor``), ignored by blind
    models, so blind and anchor runs see identical samples."""

    def __init__(self, *args, context=3, no_anchor=False, **kw):
        super().__init__(*args, **kw)
        self.W = int(context)
        self.no_anchor = no_anchor

    def __getitem__(self, idx):
        W = self.W
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        g = np.random.default_rng([self.seed, self.epoch, idx, 7331])
        stack = self.store.slice_contrasts(idx)
        target = int(rng.integers(0, 3))
        flipped = rng.random() < 0.5
        src = [c for c in range(3) if c != target]
        y = stack[target:target + 1]
        wins = [window(self.store, idx, c, 0, W) for c in src]
        u = rng.random()
        k = int(rng.integers(0, 2))
        anchor = int(g.integers(0, 2))
        art = sev = None
        if u < self.p_clean:
            pass
        elif u < self.p_clean + self.p_drop:
            wins[k] = np.zeros_like(wins[k])
            anchor = 1 - k
        else:
            art = self.artifacts[int(rng.integers(0, len(self.artifacts)))]
            sev = float(rng.uniform(self.min_severity, 1.0))
            if art == MISALIGN:
                sign = 1 if rng.random() < 0.5 else -1
                shift, sev = misalign_shift(self.store, idx, src[k], sev,
                                            sign)
                wins[k] = window(self.store, idx, src[k], shift, W)
                anchor = 1 - k
        if flipped:
            y = y[:, :, ::-1]
            wins = [w[:, :, ::-1] for w in wins]
        if art is not None and art != MISALIGN:
            # no draws on rng since sev: the centre gets the 2D corruption
            wins[k] = corrupt_window(np.ascontiguousarray(wins[k]), W, art,
                                     sev, rng, [self.seed, self.epoch, idx])
        x = np.ascontiguousarray(np.concatenate(wins, axis=0))
        code = np.zeros(2, dtype=np.float32)
        if not self.no_anchor:
            code[anchor] = 1.0
        return (torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y)),
                target, torch.from_numpy(code))


class ContextEvalDataset(Task2EvalDataset):
    """Task2EvalDataset with (2(2W+1), H, W) context inputs. Returns
    (x, y, target, mask, r, k): k is the affected source of the item (the
    aligned / anchor source of a misalignment item is 1 - k); with
    ``return_shift`` also the signed through-plane shift of source k (0 for
    other conditions). Accepts the eval-only condition (FRAC, offset).
    ``seed_context``: see corrupt_window (seed_W); with context=6 and
    seed_context=3 the central 7 slices of every window equal those of the
    context=3 dataset bit for bit (window clamping is positionwise)."""

    def __init__(self, *args, context=3, return_shift=False, seed_context=None,
                 **kw):
        super().__init__(*args, **kw)
        self.W = int(context)
        self.return_shift = return_shift
        self.seed_W = None if seed_context is None else int(seed_context)

    def __getitem__(self, j):
        W = self.W
        i, target = self.items[j]
        stack = self.store.slice_contrasts(i)
        src = [c for c in range(3) if c != target]
        y = np.ascontiguousarray(stack[target:target + 1])
        mask = metric_mask(stack, target, self.mask_protocol)
        wins = [window(self.store, i, c, 0, W) for c in src]
        r = np.ones(2, dtype=np.float32)
        pick = np.random.default_rng([EVAL_SEED, i, target])
        k = int(pick.integers(0, 2))
        mixed_art = int(pick.integers(0, len(self.artifacts)))
        mixed_lvl = int(pick.integers(0, len(LEVELS)))
        shift = 0.0
        if isinstance(self.condition, tuple) and self.condition[0] == FRAC:
            # evaluation-only: a non-integer through-plane offset (partial
            # volume); the right slice is not in the window, only its
            # neighbours' interpolations are
            assert self.action == "keep"
            off = float(self.condition[1])
            rng = np.random.default_rng([EVAL_SEED, i, target, 77,
                                         int(round(off * 1000))])
            sign = 1 if rng.random() < 0.5 else -1
            shift = frac_shift(self.store, i, off, sign)
            wins[k] = window_frac(self.store, i, src[k], shift, W)
            r[k] = reliability_from_severity(
                min(1.0, off / MISALIGN_MAX_SLICES))
        elif self.condition != "clean":
            if self.condition == "mixed":
                art, sev = self.artifacts[mixed_art], LEVELS[mixed_lvl][1]
            else:
                art, sev = self.condition
            if self.action == "drop":
                wins[k] = np.zeros_like(wins[k])
                r[k] = 0.0
            else:
                base = [EVAL_SEED, i, target, TASK2_ARTIFACTS.index(art),
                        int(round(sev * 1000))]
                rng = np.random.default_rng(base)
                if art == MISALIGN:
                    sign = 1 if rng.random() < 0.5 else -1
                    shift, sev = misalign_shift(self.store, i, src[k], sev,
                                                sign)
                    wins[k] = window(self.store, i, src[k], shift, W)
                else:
                    wins[k] = corrupt_window(wins[k], W, art, sev, rng, base,
                                             seed_W=self.seed_W)
                r[k] = reliability_from_severity(sev)
        x = np.ascontiguousarray(np.concatenate(wins, axis=0))
        out = (torch.from_numpy(x), torch.from_numpy(y), target,
               torch.from_numpy(mask)[None], torch.from_numpy(r), k)
        return out + (float(shift),) if self.return_shift else out
