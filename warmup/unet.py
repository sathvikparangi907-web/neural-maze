"""Tiny U-Net for 28x28 MNIST images: 2 down blocks, a middle block, 2 up blocks."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Two convolutions plus a shortcut. `emb` scales and shifts the features."""

    def __init__(self, cin, cout, cemb):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(cemb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, ch=64, cemb=256):
        super().__init__()
        self.register_buffer("freqs", torch.logspace(0, 2, 64))
        self.label = nn.Embedding(10, 128)  # one learned vector per digit
        self.mlp = nn.Sequential(nn.Linear(128, cemb), nn.SiLU(), nn.Linear(cemb, cemb), nn.SiLU())
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.down1 = Block(ch, ch, cemb)
        self.down2 = Block(ch, 2 * ch, cemb)
        self.mid = Block(2 * ch, 2 * ch, cemb)
        self.up2 = Block(2 * ch + 2 * ch, 2 * ch, cemb)  # from below + skip from down2
        self.up1 = Block(2 * ch + ch, ch, cemb)          # from below + skip from down1
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t, y):
        """x: (B, 1, 28, 28) noisy images. t: (B,) noise level, roughly 0 to 1. y: (B,) digit 0-9."""
        angles = t[:, None] * self.freqs
        t_emb = torch.cat([angles.sin(), angles.cos()], dim=1)  # (B, 128)
        emb = self.mlp(t_emb + self.label(y))
        a = self.down1(self.inp(x), emb)            # (B,  64, 28, 28)
        b = self.down2(F.avg_pool2d(a, 2), emb)     # (B, 128, 14, 14)
        h = self.mid(F.avg_pool2d(b, 2), emb)       # (B, 128,  7,  7)
        h = self.up2(torch.cat([F.interpolate(h, scale_factor=2), b], dim=1), emb)  # 14x14
        h = self.up1(torch.cat([F.interpolate(h, scale_factor=2), a], dim=1), emb)  # 28x28
        return self.out(h)
