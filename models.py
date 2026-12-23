"""Baseline models for cross-contrast MRI synthesis (Task 1 / Task 2).

Three architectures, all mapping a 2-channel input (the two available
contrasts, z-scored) to a 1-channel prediction of the held-out contrast:

- ``UNet``: the field's standard 2D U-Net workhorse, modernized in the usual
  way (GroupNorm + SiLU, bilinear-upsample + conv instead of transposed
  conv). Base width 64, four resolution levels.

- ``NAFNet``: a clean-room implementation of the architecture from
  Chen et al., "Simple Baselines for Image Restoration", ECCV 2022
  (arXiv:2204.04676), in the width-32 configuration the official
  repository ships for SIDD (enc blocks [2,2,4,8], middle 12, dec blocks
  [2,2,2,2]; 34.4M params in our 2-in/1-out adaptation).
  Implemented here from the paper's description (NAFBlock with LayerNorm2d,
  SimpleGate, simplified channel attention, learnable per-channel residual
  scales beta/gamma); no code was copied from the official repository.
  Citation: Chen et al., ECCV 2022. The official implementation is
  MIT-licensed (https://github.com/megvii-research/NAFNet).

- ``Restormer``: a clean-room implementation of the architecture from
  Zamir et al., "Restormer: Efficient Transformer for High-Resolution
  Image Restoration", CVPR 2022 (arXiv:2111.09881), in the official
  configuration (dim 48, encoder/latent blocks [4, 6, 6, 8], refinement
  4, heads [1, 2, 4, 8], GDFN expansion 2.66, WithBias LayerNorm):
  Transformer blocks built from MDTA (multi-DConv-head transposed
  self-attention — attention across channels, with depthwise-conv
  QKV projections) and GDFN (gated depthwise-conv feed-forward), a
  4-level encoder-decoder with PixelUnshuffle/PixelShuffle resampling
  (the same Downsample/Upsample modules as NAFNet above) and 1x1
  channel-reduction after the level-3/2 skip concatenations.
  Implemented here from the paper's description; no code was copied
  from the official repository. One deliberate deviation: the paper's
  global residual (output = prediction + input image) is dropped —
  our input and target are different contrasts with different channel
  counts, so an identity shortcut does not exist (same reasoning as
  the other baselines). Citation: Zamir et al., CVPR 2022. The
  official implementation is Apache-2.0-licensed
  (https://github.com/swz30/Restormer).

All baselines predict the target contrast directly (no global residual):
the input has 2 channels and the target is a *different* contrast, so an
identity shortcut does not exist. Residual prediction enters with the
proposed method (DESIGN.md section 4), not the baselines.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# U-Net
# --------------------------------------------------------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Standard 2D U-Net. in_ch=2 (source contrasts), out_ch=1 (target)."""

    def __init__(self, in_ch=2, out_ch=1, base=64):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 8, base * 16))
        self.up1 = self._up(base * 16, base * 8)
        self.up2 = self._up(base * 8, base * 4)
        self.up3 = self._up(base * 4, base * 2)
        self.up4 = self._up(base * 2, base)
        self.outc = nn.Conv2d(base, out_ch, 1)

    @staticmethod
    def _up(in_ch, out_ch):
        return nn.ModuleDict({
            "up": nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            "conv": DoubleConv(in_ch + out_ch, out_ch),
        })

    def _up_forward(self, stage, x, skip):
        x = stage["up"](x)
        x = torch.cat([skip, x], dim=1)
        return stage["conv"](x)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self._up_forward(self.up1, x5, x4)
        x = self._up_forward(self.up2, x, x3)
        x = self._up_forward(self.up3, x, x2)
        x = self._up_forward(self.up4, x, x1)
        return self.outc(x)


# --------------------------------------------------------------------------
# NAFNet (Chen et al., ECCV 2022) — width-32 configuration
# --------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over each spatial location (NAFNet's norm)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c, dw_expand=2, ffn_expand=2, dropout=0.0):
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, 1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        self.sg = SimpleGate()
        # simplified channel attention (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1),
        )
        self.conv3 = nn.Conv2d(c, c, 1)
        self.dropout1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        ffn_ch = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, 1)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, 1)
        self.dropout2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        inp = x
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        y = self.dropout1(y)
        x = inp + y * self.beta

        y = self.norm2(x)
        y = self.conv4(y)
        y = self.sg(y)
        y = self.conv5(y)
        y = self.dropout2(y)
        return x + y * self.gamma


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch * 2, 3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class NAFNet(nn.Module):
    """NAFNet, width-32 configuration: enc [2,2,4,8], middle 12, dec [2,2,2,2].

    Skip connections are additive, as in the original architecture.
    """

    def __init__(self, in_ch=2, out_ch=1, width=32,
                 enc_blk_nums=(2, 2, 4, 8), middle_blk_num=12,
                 dec_blk_nums=(2, 2, 2, 2), dropout=0.0):
        super().__init__()
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.ending = nn.Conv2d(width, out_ch, 3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(
                *[NAFBlock(ch, dropout=dropout) for _ in range(num)]))
            self.downs.append(Downsample(ch))
            ch *= 2

        self.middle = nn.Sequential(
            *[NAFBlock(ch, dropout=dropout) for _ in range(middle_blk_num)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num in dec_blk_nums:
            self.ups.append(Upsample(ch))
            ch //= 2
            self.decoders.append(nn.Sequential(
                *[NAFBlock(ch, dropout=dropout) for _ in range(num)]))

    def forward(self, x):
        x = self.intro(x)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = up(x)
            x = x + skip
            x = decoder(x)
        return self.ending(x)


# --------------------------------------------------------------------------
# Restormer (Zamir et al., CVPR 2022) — official configuration
# --------------------------------------------------------------------------

class BiasFreeLayerNorm(nn.Module):
    """LayerNorm over channels at each spatial location, without mean
    subtraction or bias (Restormer's BiasFree variant)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x):
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = x / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None]


class WithBiasLayerNorm(nn.Module):
    """LayerNorm over channels at each spatial location, with learnable
    weight and bias (Restormer's default WithBias variant)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def _restormer_norm(kind, channels):
    if kind == "BiasFree":
        return BiasFreeLayerNorm(channels)
    return WithBiasLayerNorm(channels)


class MDTA(nn.Module):
    """Multi-DConv-head transposed self-attention.

    Q/K/V come from 1x1 convs followed by 3x3 depthwise convs; attention
    is computed across the channel dimension (per head, over that head's
    channel slice), with L2-normalized Q/K and a learnable per-head
    temperature. Cost is linear in spatial size, which is what makes the
    transformer usable at 256x256.
    """

    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1,
                                groups=dim * 3, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w)
        k = k.reshape(b, self.num_heads, head_dim, h * w)
        v = v.reshape(b, self.num_heads, head_dim, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.temperature,
                             dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class GDFN(nn.Module):
    """Gated-DConv feed-forward network: project in to 2x hidden
    channels, depthwise 3x3 conv, split, GELU-gate one half by the
    other, project out."""

    def __init__(self, dim, expansion=2.66, bias=False):
        super().__init__()
        hidden = int(dim * expansion)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1,
                            groups=hidden * 2, bias=bias)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        a, b = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(a) * b)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, expansion=2.66, bias=False,
                 norm_type="WithBias"):
        super().__init__()
        self.norm1 = _restormer_norm(norm_type, dim)
        self.attn = MDTA(dim, num_heads, bias=bias)
        self.norm2 = _restormer_norm(norm_type, dim)
        self.ffn = GDFN(dim, expansion=expansion, bias=bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class Restormer(nn.Module):
    """Restormer, official configuration: dim 48, encoder/latent blocks
    [4, 6, 6, 8], 4 refinement blocks, heads [1, 2, 4, 8].

    4-level encoder-decoder. Skip features are concatenated; 1x1 convs
    halve the channels after the level-3 and level-2 concatenations,
    while the level-1 decoder and refinement stage run at 2*dim on the
    concatenated features, as in the original. No global input residual
    (see module docstring).

    Gradient checkpointing is applied per Transformer block during
    training (``grad_ckpt``): at batch 16 on full 256x256 slices the
    uncheckpointed activations exceed 32 GB (the official training
    recipe uses 128x128 crops). Checkpointing is a pure memory
    implementation detail — same batch, loss, and optimizer trajectory
    up to the usual nondeterminism — at roughly +1 forward of recompute
    per block in the backward pass.
    """

    def __init__(self, in_ch=2, out_ch=1, dim=48,
                 num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), expansion=2.66, bias=False,
                 norm_type="WithBias", grad_ckpt=True):
        super().__init__()
        self.grad_ckpt = grad_ckpt

        def stage(d, n, h):
            return nn.ModuleList([
                TransformerBlock(d, h, expansion=expansion, bias=bias,
                                 norm_type=norm_type) for _ in range(n)])

        self.patch_embed = nn.Conv2d(in_ch, dim, 3, padding=1, bias=bias)

        self.encoder1 = stage(dim, num_blocks[0], heads[0])
        self.down1 = Downsample(dim)
        self.encoder2 = stage(dim * 2, num_blocks[1], heads[1])
        self.down2 = Downsample(dim * 2)
        self.encoder3 = stage(dim * 4, num_blocks[2], heads[2])
        self.down3 = Downsample(dim * 4)
        self.latent = stage(dim * 8, num_blocks[3], heads[3])

        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder3 = stage(dim * 4, num_blocks[2], heads[2])
        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder2 = stage(dim * 2, num_blocks[1], heads[1])
        self.up1 = Upsample(dim * 2)
        self.decoder1 = stage(dim * 2, num_blocks[0], heads[0])
        self.refinement = stage(dim * 2, num_refinement_blocks, heads[0])
        self.output = nn.Conv2d(dim * 2, out_ch, 3, padding=1, bias=bias)

    def _run_stage(self, blocks, x):
        for blk in blocks:
            if self.grad_ckpt and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        e1 = self._run_stage(self.encoder1, self.patch_embed(x))
        e2 = self._run_stage(self.encoder2, self.down1(e1))
        e3 = self._run_stage(self.encoder3, self.down2(e2))
        lat = self._run_stage(self.latent, self.down3(e3))
        d3 = self._run_stage(
            self.decoder3, self.reduce3(torch.cat([self.up3(lat), e3], dim=1)))
        d2 = self._run_stage(
            self.decoder2, self.reduce2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = self._run_stage(
            self.decoder1, torch.cat([self.up1(d2), e1], dim=1))
        return self.output(self._run_stage(self.refinement, d1))


def build_model(name, in_ch=2, out_ch=1):
    if name == "unet":
        return UNet(in_ch=in_ch, out_ch=out_ch, base=64)
    if name == "nafnet32":
        return NAFNet(in_ch=in_ch, out_ch=out_ch, width=32)
    if name == "restormer":
        return Restormer(in_ch=in_ch, out_ch=out_ch, dim=48)
    if name in ("aginet", "resunet"):       # AGI-Net and its plain ResUNet (published.py)
        from published import AGINet
        return AGINet(in_ch=in_ch, out_ch=out_ch, rolling=name == "aginet")
    raise ValueError(f"unknown model {name!r}")


if __name__ == "__main__":
    for name in ("unet", "nafnet32", "restormer"):
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        y = m(torch.randn(2, 2, 256, 256))
        print(f"{name}: {n/1e6:.1f}M params, out {tuple(y.shape)}")
