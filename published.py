"""AGI-Net (Song et al., IEEE TMI 2026; arXiv:2411.14684v2), written from the paper.

The authors' repository holds only their rolling-convolution operator, without a licence, so
nothing is copied from it. The module below follows Section III of the paper:

- Cross Group Attention (Eqs. 1-2): per group, the average-pooled features and their
  channel-shuffled version go through a grouped 1x1 convolution and a sigmoid; the result
  scales the input channels.
- Group-wise Rolling (Eqs. 3-4): a routing function (grouped 3x3 convolution, layer norm,
  GELU, average pooling) predicts for each of n groups a kernel offset (o_x, o_y), without
  activation, and a scale factor (sigmoid). Each group's kernels are rolled cyclically by the
  offset, with bilinear interpolation between whole steps, scaled, and used as one ordinary
  convolution. Offset weights start at 0, the scale branch at weight 0 and bias 1.
- Network (Section III-C): a ResUNet with three down-sampling stages, a body and three
  up-sampling stages, two residual blocks z + F(relu(F(z))) each; the module replaces the
  first convolution of each block in the three down stages, the body and the first up stage;
  n = 8.

The paper does not give the channel widths. 64-128-256 with a 512-channel body gives 17.02 M
parameters for the plain ResUNet (the paper: 17.04). The parameter counts of its Table VII for
n = 1 to 16 fit two routing convolutions, one per branch, so there are two here: 19.12 M at
n = 8 (the paper: 19.15).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def roll_kernels(w, off):
    """w (N, A, C, k, k), off (N, 2) real -> cyclically rolled kernels, bilinear in off."""
    N, A, C, k, _ = w.shape
    lo = torch.floor(off)
    f = (off - lo).to(w.dtype)
    r = torch.arange(k, device=w.device)
    out = 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            sh = lo.long() + torch.tensor([dy, dx], device=w.device)
            iy = (r[None] - sh[:, :1]) % k                      # (N, k): source rows
            ix = (r[None] - sh[:, 1:]) % k
            v = w.gather(3, iy[:, None, None, :, None].expand(N, A, C, k, k))
            v = v.gather(4, ix[:, None, None, None, :].expand(N, A, C, k, k))
            a = (f[:, 0] if dy else 1 - f[:, 0]) * (f[:, 1] if dx else 1 - f[:, 1])
            out = out + a[:, None, None, None, None] * v
    return out


class CAGR(nn.Module):
    """Cross Group Attention and Group-wise Rolling in place of a 3x3 convolution."""

    def __init__(self, c_in, c_out, groups=8, k=3):
        super().__init__()
        assert c_in % groups == 0
        self.n, self.k, self.c_in, self.c_out = groups, k, c_in, c_out
        self.attn = nn.Conv2d(2 * c_in, c_in, 1, groups=groups)
        self.route = nn.ModuleList([nn.Conv2d(c_in, c_in, 3, padding=1, groups=groups)
                                    for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(c_in) for _ in range(2)])
        self.offset = nn.Linear(c_in, 2 * groups)
        self.scale = nn.Linear(c_in, groups)
        for m in (self.offset, self.scale):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.ones_(self.scale.bias)
        self.weight = nn.Parameter(torch.empty(groups, c_out, c_in // groups, k, k))
        nn.init.kaiming_normal_(self.weight.view(-1, c_in, k, k), nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(c_out))

    def forward(self, x):
        B, C, H, W = x.shape
        n, m = self.n, C // self.n
        z = x.mean((2, 3)).view(B, n, m)
        zs = z.transpose(1, 2).reshape(B, n, m)                 # channel shuffle
        a = self.attn(torch.cat([z, zs], 2).view(B, 2 * C, 1, 1)).sigmoid()
        x = x * a
        ro, rs = (F.gelu(g(f(x).permute(0, 2, 3, 1))).mean((1, 2)) for f, g in zip(self.route, self.norm))
        with torch.autocast(x.device.type, enabled=False):      # bf16 is too coarse for offsets
            off = self.offset(ro.float()).view(B * n, 2)
            lam = self.scale(rs.float()).sigmoid().view(B, n, 1, 1, 1, 1)
        w = self.weight[None].expand(B, -1, -1, -1, -1, -1).reshape(B * n, self.c_out, m, self.k, self.k)
        w = roll_kernels(w, off).view(B, n, self.c_out, m, self.k, self.k) * lam
        w = w.transpose(1, 2).reshape(B * self.c_out, C, self.k, self.k)
        y = F.conv2d(x.reshape(1, B * C, H, W), w.to(x.dtype), padding=self.k // 2, groups=B)
        return y.view(B, self.c_out, H, W) + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, c, rolling, groups):
        super().__init__()
        self.c1 = CAGR(c, c, groups) if rolling else nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, z):
        return z + self.c2(F.relu(self.c1(z)))


class AGINet(nn.Module):
    """ResUNet, with ``rolling`` stages as in the paper (rolling=False: the plain ResUNet)."""

    def __init__(self, in_ch=2, out_ch=1, base=64, rolling=True, groups=8):
        super().__init__()
        c = [base, 2 * base, 4 * base, 8 * base]

        def stage(ch, roll):
            return nn.Sequential(Block(ch, roll, groups), Block(ch, roll, groups))
        self.intro = nn.Conv2d(in_ch, c[0], 3, padding=1)
        self.down = nn.ModuleList([stage(c[i], rolling) for i in range(3)])
        self.pool = nn.ModuleList([nn.Conv2d(c[i], c[i + 1], 2, stride=2) for i in range(3)])
        self.body = stage(c[3], rolling)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in (2, 1, 0)])
        self.dec = nn.ModuleList([stage(c[2], rolling), stage(c[1], False), stage(c[0], False)])
        self.out = nn.Conv2d(c[0], out_ch, 3, padding=1)

    def forward(self, x):
        x = self.intro(x)
        skips = []
        for s, p in zip(self.down, self.pool):
            x = s(x)
            skips.append(x)
            x = p(x)
        x = self.body(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = d(u(x) + s)
        return self.out(x)


if __name__ == "__main__":
    for roll in (False, True):
        net = AGINet(rolling=roll)
        print("AGI-Net" if roll else "ResUNet", round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "M")
    # a whole-step offset is a cyclic roll; a zero offset leaves the kernel alone
    w = torch.randn(3, 5, 2, 3, 3)
    assert torch.allclose(roll_kernels(w, torch.zeros(3, 2)), w)
    s = torch.tensor([[1.0, -2.0]] * 3)
    assert torch.allclose(roll_kernels(w, s), torch.roll(w, (1, -2), (3, 4)))
    h = roll_kernels(w, torch.tensor([[0.5, 0.0]] * 3))
    assert torch.allclose(h, 0.5 * (w + torch.roll(w, 1, 3)), atol=1e-6)
    # at initialisation the module is an ordinary convolution of the attended input, scaled
    m = CAGR(16, 8)
    x = torch.randn(2, 16, 12, 12)
    a = m.attn(torch.cat([(z := x.mean((2, 3)).view(2, 8, 2)), z.transpose(1, 2).reshape(2, 8, 2)], 2)
               .view(2, 32, 1, 1)).sigmoid()
    ref = F.conv2d(x * a, m.weight.transpose(0, 1).reshape(8, 16, 3, 3) * torch.tensor(1.0).sigmoid(),
                   m.bias, padding=1)
    assert torch.allclose(m(x), ref, atol=1e-5)
    net(torch.randn(1, 2, 64, 64)).mean().backward()
    for n, want in ((1, 33.58), (2, 25.31), (4, 21.19), (8, 19.15), (16, 18.18)):
        got = sum(p.numel() for p in AGINet(groups=n).parameters()) / 1e6
        print(f"n = {n}: {got:.2f} M (paper {want})")
        assert abs(got - want) < 0.05
    print("checks passed")
