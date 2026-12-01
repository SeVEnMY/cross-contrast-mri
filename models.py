"""Baseline models for cross-contrast MRI synthesis (Task 1 / Task 2).

Two architectures, both mapping a 2-channel input (the two available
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

Both baselines predict the target contrast directly (no global residual):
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


def build_model(name, in_ch=2, out_ch=1):
    if name == "unet":
        return UNet(in_ch=in_ch, out_ch=out_ch, base=64)
    if name == "nafnet32":
        return NAFNet(in_ch=in_ch, out_ch=out_ch, width=32)
    raise ValueError(f"unknown model {name!r}")


if __name__ == "__main__":
    for name in ("unet", "nafnet32"):
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        y = m(torch.randn(2, 2, 256, 256))
        print(f"{name}: {n/1e6:.1f}M params, out {tuple(y.shape)}")
