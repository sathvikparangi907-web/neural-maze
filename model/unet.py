"""The U-Net used by every model: images in, images out, steered by a conditioning vector."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Every position looks at every other position, so far apart parts of the picture can agree."""

    def __init__(self, c, head_size=64):
        super().__init__()
        self.heads = max(1, c // head_size)
        self.norm, self.qkv, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, -1, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))


class Block(nn.Module):
    """Residual block. The conditioning vector scales and shifts the features (adaptive GroupNorm)."""

    def __init__(self, cin, cout, cond_dim, attention=False):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.attention = Attention(cout) if attention else nn.Identity()
        nn.init.zeros_(self.conv2.weight)  # every block starts as a plain shortcut
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond(cond)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return self.attention(h + self.skip(x))


class UNet(nn.Module):
    """One level per entry in channels; each level halves the picture size.

    attention: which levels get it. For 64x64 pictures level 2 is 16x16 and level 3 is 8x8.
    """

    def __init__(self, cin, cout, channels=(64, 128, 256, 256), blocks=2, cond_dim=256, attention=()):
        super().__init__()
        self.inp = nn.Conv2d(cin, channels[0], 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = channels[0]
        for level, ch in enumerate(channels):
            self.down.append(nn.ModuleList(Block(c if b == 0 else ch, ch, cond_dim, level in attention)
                                           for b in range(blocks)))
            c = ch
        self.mid = Block(c, c, cond_dim, level in attention)
        for level, ch in reversed(list(enumerate(channels))):  # the first block also gets the skip connection
            self.up.append(nn.ModuleList(Block(c + ch if b == 0 else ch, ch, cond_dim, level in attention)
                                         for b in range(blocks)))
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
