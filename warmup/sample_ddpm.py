"""Generate a grid of 64 images of one digit from the trained DDPM.

    python -m warmup.sample_ddpm --digit 7
"""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from warmup.ddpm import CKPT, DEV, T, alpha_bar, beta
from warmup.unet import UNet


@torch.no_grad()
def sample(net, y):
    """y: (B,) the digit wanted for each image."""
    n = len(y)
    x = torch.randn(n, 1, 28, 28, device=DEV)  # start from pure noise
    for t in reversed(range(T)):
        eps = net(x, torch.full((n,), t / T, device=DEV), y)
        # remove a little of the predicted noise ...
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * eps) / (1 - beta[t]).sqrt()
        if t > 0:  # ... and add a bit of fresh noise, except at the last step
            x = x + beta[t].sqrt() * torch.randn_like(x)
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--digit", type=int, default=7, choices=range(10))
    digit = ap.parse_args().digit
    torch.manual_seed(0)
    net = UNet().to(DEV).eval()
    net.load_state_dict(torch.load(CKPT, map_location=DEV))
    path = Path(f"outputs/mnist/ddpm_digit_{digit}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    y = torch.full((64,), digit, device=DEV)
    save_image(sample(net, y).clamp(-1, 1) / 2 + 0.5, path, nrow=8)
    print("saved", path)
