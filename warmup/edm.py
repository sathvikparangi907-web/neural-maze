"""EDM (Karras et al. 2022) on MNIST: same U-Net as DDPM, far fewer sampling steps.

    python -m warmup.edm --steps 500      # quick trial
    python -m warmup.edm                  # full run
    python -m warmup.edm --compare        # 4 vs 10 vs 50 sampling steps, from the saved weights
"""
import argparse
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from warmup.ddpm import DEV, load_data
from warmup.unet import UNet

CKPT = Path("checkpoints/mnist_edm.pt")
SIGMA_DATA = 0.5  # assumed std of the data; our scaled MNIST measures 0.616


def denoise(net, x, sigma, y):
    """Preconditioned network: estimate the clean image from x = clean + sigma * noise."""
    s = sigma.view(-1, 1, 1, 1)
    total = s ** 2 + SIGMA_DATA ** 2
    c_skip = SIGMA_DATA ** 2 / total           # how much of the noisy input to keep
    c_out = s * SIGMA_DATA / total.sqrt()      # how much the network may change
    c_in = 1 / total.sqrt()                    # brings the input to a normal size
    c_noise = sigma.log() / 4                  # tells the network how noisy the input is
    with torch.autocast(DEV, dtype=torch.bfloat16):
        out = net(c_in * x, c_noise, y)
    return c_skip * x + c_out * out.float()


def edm_loss(net, x, y, sigma=None):
    if sigma is None:  # log-normal: mostly medium noise, where there is most to learn
        sigma = (-1.2 + 1.2 * torch.randn(len(x), device=x.device)).exp()
    s = sigma.view(-1, 1, 1, 1)
    weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2  # makes every noise level count equally
    noisy = x + s * torch.randn_like(x)
    return (weight * (denoise(net, noisy, sigma, y) - x) ** 2).mean()


def karras_sigmas(steps, sigma_max=80.0, sigma_min=0.002, rho=7):
    """Noise levels to visit: big jumps at high noise, small ones near the end, then 0."""
    ramp = torch.linspace(0, 1, steps, device=DEV)
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return torch.cat([(hi + ramp * (lo - hi)) ** rho, torch.zeros(1, device=DEV)])


@torch.no_grad()
def sample(net, y, steps, noise):
    """Euler sampler: one network call per step."""
    sigmas = karras_sigmas(steps)
    x = sigmas[0] * noise
    for sigma, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        slope = (x - denoise(net, x, sigma.expand(len(y)), y)) / sigma  # direction of the noise
        x = x + (sigma_next - sigma) * slope                            # step to the lower noise level
    return x


def train(steps, batch=256, lr=3e-4):
    torch.manual_seed(0)
    images, labels = load_data()
    net = UNet().to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    total, count, start = 0.0, 0, time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(images), (batch,), device=DEV)
        loss = edm_loss(net, images[i], labels[i])
        opt.zero_grad()
        loss.backward()
        opt.step()

        total, count = total + loss.detach(), count + 1
        if step % 500 == 0 or step in (100, 200, 300, 400):
            print(f"step {step:6d}  loss {total / count:.4f}  {step / (time.time() - start):.1f} it/s", flush=True)
            total, count = 0.0, 0
    CKPT.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), CKPT)
    print("saved", CKPT)


def compare(step_counts=(4, 10, 50)):
    """One row per step count. Every row uses the same starting noise and the digits 0-9."""
    torch.manual_seed(0)
    net = UNet().to(DEV).eval()
    net.load_state_dict(torch.load(CKPT, map_location=DEV))
    y, noise = torch.arange(10, device=DEV), torch.randn(10, 1, 28, 28, device=DEV)
    sample(net, y, 4, noise)  # warm-up, so the first timing is fair
    rows = []
    for steps in step_counts:
        torch.cuda.synchronize()
        start = time.time()
        rows.append(sample(net, y, steps, noise))
        torch.cuda.synchronize()
        print(f"{steps:3d} steps: {1000 * (time.time() - start):.0f} ms for 10 images")
    path = Path("outputs/mnist/edm_4_10_50_steps.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat(rows).clamp(-1, 1) / 2 + 0.5
    save_image(torch.nn.functional.interpolate(grid, scale_factor=3), path, nrow=10, padding=4)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--compare", action="store_true", help="skip training")
    args = ap.parse_args()
    if not args.compare:
        train(args.steps)
    compare()
