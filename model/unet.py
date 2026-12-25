"""The U-Net used by every model: images in, images out, steered by a conditioning vector."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Residual block. The conditioning vector scales and shifts the features (adaptive GroupNorm)."""

    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight)  # every block starts as a plain shortcut
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond(cond)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return h + self.skip(x)


class UNet(nn.Module):
    """One level per entry in channels; each level halves the picture size."""

    def __init__(self, cin, cout, channels=(64, 128, 256, 256), blocks=2, cond_dim=256):
        super().__init__()
        self.inp = nn.Conv2d(cin, channels[0], 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = channels[0]
        for ch in channels:
            self.down.append(nn.ModuleList(Block(c if b == 0 else ch, ch, cond_dim) for b in range(blocks)))
            c = ch
        self.mid = Block(c, c, cond_dim)
        for ch in reversed(channels):  # the first block also gets the skip connection
            self.up.append(nn.ModuleList(Block(c + ch if b == 0 else ch, ch, cond_dim) for b in range(blocks)))
            c = ch
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))

    def forward(self, x, cond):
        h, skips = self.inp(x), []
        for level, level_blocks in enumerate(self.down):
            if level > 0:
                h = F.avg_pool2d(h, 2)
            for block in level_blocks:
                h = block(h, cond)
            skips.append(h)
        h = self.mid(h, cond)
        for level, level_blocks in enumerate(self.up):
            if level > 0:
                h = F.interpolate(h, scale_factor=2)
            h = torch.cat([h, skips.pop()], dim=1)
            for block in level_blocks:
                h = block(h, cond)
        return self.out(h)
