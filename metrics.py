"""Evaluation metrics, all computed in the z-score space of the stored
slices (see TRAINING.md for the full conventions and their rationale).

- PSNR: per-sample, MSE over the brain mask only, data_range = 8.0
  (the z-score window [-4, +4]); averaged over samples.
- SSIM: gaussian-window (11, sigma 1.5) SSIM map with data_range = 8.0,
  averaged over brain-mask pixels, then over samples.
- LPIPS: AlexNet LPIPS on full slices (not masked), inputs mapped from
  the z-score window [-4, +4] to [-1, +1] and replicated to 3 channels.
"""
import torch
import torch.nn.functional as F

DATA_RANGE = 8.0


def _gaussian_kernel(win=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(win, device=device, dtype=dtype) - win // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x, y, data_range=DATA_RANGE):
    """Per-pixel SSIM map for (B, 1, H, W) tensors."""
    k = _gaussian_kernel(device=x.device, dtype=x.dtype)
    pad = 5
    mu_x = F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), k)
    mu_y = F.conv2d(F.pad(y, [pad] * 4, mode="reflect"), k)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    s_x = F.conv2d(F.pad(x * x, [pad] * 4, mode="reflect"), k) - mu_x2
    s_y = F.conv2d(F.pad(y * y, [pad] * 4, mode="reflect"), k) - mu_y2
    s_xy = F.conv2d(F.pad(x * y, [pad] * 4, mode="reflect"), k) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    return ((2 * mu_xy + c1) * (2 * s_xy + c2)) / \
           ((mu_x2 + mu_y2 + c1) * (s_x + s_y + c2))


def ssim_loss(x, y, data_range=DATA_RANGE):
    """1 - mean SSIM over the full image (training surrogate)."""
    return 1.0 - ssim_map(x, y, data_range).mean()


def _as_mask(mask, ref):
    mask = mask.to(ref.dtype)
    if mask.dim() == ref.dim() - 1:      # (B, H, W) -> (B, 1, H, W)
        mask = mask.unsqueeze(1)
    return mask


@torch.no_grad()
def masked_psnr(pred, target, mask, data_range=DATA_RANGE):
    """Per-sample masked PSNR; returns a (B,) tensor."""
    mask = _as_mask(mask, pred)
    diff2 = (pred - target) ** 2 * mask
    mse = diff2.flatten(1).sum(1) / mask.flatten(1).sum(1).clamp(min=1)
    return 10 * torch.log10(data_range ** 2 / mse.clamp(min=1e-12))


@torch.no_grad()
def masked_ssim(pred, target, mask, data_range=DATA_RANGE):
    """Per-sample SSIM-map mean over mask pixels; returns a (B,) tensor."""
    mask = _as_mask(mask, pred)
    m = ssim_map(pred.float(), target.float(), data_range)
    return (m * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp(min=1)


class LPIPSScorer:
    """AlexNet LPIPS with the documented z-score -> [-1, +1] mapping."""

    def __init__(self, device):
        import lpips
        self.model = lpips.LPIPS(net="alex").to(device).eval()
        self.device = device

    @torch.no_grad()
    def score(self, pred, target):
        """pred/target: (B, 1, H, W) z-scored. Returns a (B,) tensor."""
        p = (pred / 4.0).clamp(-1, 1).repeat(1, 3, 1, 1)
        t = (target / 4.0).clamp(-1, 1).repeat(1, 3, 1, 1)
        return self.model(p, t).flatten()
