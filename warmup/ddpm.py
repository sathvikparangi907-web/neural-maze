"""DDPM on MNIST: add a random amount of noise, train the U-Net to predict that noise.
The U-Net is also told which digit it is, so we can ask for one when sampling.

    python -m warmup.ddpm --steps 500      # quick trial
    python -m warmup.ddpm                  # full run
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST

from warmup.unet import UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path("checkpoints/mnist_ddpm_class.pt")

T = 1000
beta = torch.linspace(1e-4, 0.02, T, device=DEV)  # noise added at each step
alpha_bar = torch.cumprod(1 - beta, 0)            # how much clean image is left at step t


def add_noise(x, noise, t):
    """Jump straight from the clean image to noise step t."""
    ab = alpha_bar[t].view(-1, 1, 1, 1)
    return ab.sqrt() * x + (1 - ab).sqrt() * noise


def load_data():
    data = MNIST(Path.home() / "datasets", train=True, download=True)
    images = (data.data[:, None].float() / 127.5 - 1).to(DEV)  # (60000, 1, 28, 28) in [-1, 1]
    return images, data.targets.to(DEV)


def train(steps, batch=256, lr=3e-4):
    torch.manual_seed(0)
    images, labels = load_data()
    net = UNet().to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    total, start = 0.0, time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(images), (batch,), device=DEV)
        x, y = images[i], labels[i]
        t = torch.randint(0, T, (batch,), device=DEV)
        noise = torch.randn_like(x)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            pred = net(add_noise(x, noise, t), t / T, y)
        loss = F.mse_loss(pred.float(), noise)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.detach()
        if step % 100 == 0 and step <= 500 or step % 500 == 0:
            n = 100 if step <= 500 else 500
            print(f"step {step:6d}  loss {total / n:.4f}  {step / (time.time() - start):.1f} it/s", flush=True)
            total = 0.0
    CKPT.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), CKPT)
    print("saved", CKPT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000)
    train(ap.parse_args().steps)
