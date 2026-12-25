"""Diffusion model of the game: cleans a noisy next frame, given 4 past frames and the action.

EDM preconditioning and loss (Karras et al. 2022), as in warmup/edm.py.
"""
import torch
import torch.nn as nn

from model.dataset import ACTIONS, CONTEXT
from model.unet import UNet
from sample import sample

SIGMA_DATA = 0.5  # assumed size of the data; our frames measure 0.51 (root mean square)
NO_ACTION = len(ACTIONS)  # stands for "action hidden"


class EDM(nn.Module):
    def __init__(self, channels=(64, 128, 256, 256), blocks=1, cond_dim=256, attention=(2, 3),
                 action_dropout=0.1, sampling_steps=16, heun=False):
        super().__init__()
        self.action_dropout, self.sampling_steps, self.heun = action_dropout, sampling_steps, heun
        self.register_buffer("freqs", torch.logspace(0, 2, cond_dim // 2))
        self.action = nn.Embedding(len(ACTIONS) + 1, cond_dim)
        self.noise = nn.Linear(cond_dim, cond_dim)
        self.context_noise = nn.Linear(cond_dim, cond_dim)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.unet = UNet(3 + 3 * CONTEXT, 3, channels, blocks, cond_dim, attention)

    def waves(self, level):
        angles = level[:, None] * self.freqs
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    def condition(self, sigma, action, context_noise):
        """One vector that tells every block the noise level, the action and how noisy the context is."""
        if self.training:  # sometimes hide the action, so guidance is possible later
            action = action.where(torch.rand(len(action), device=action.device) >= self.action_dropout, NO_ACTION)
        return self.mlp(self.noise(self.waves(sigma.log() / 4)) + self.action(action)
                        + self.context_noise(self.waves(context_noise)))

    def denoise(self, x, sigma, context, action, context_noise=None):
        """Estimate the clean frame from x = clean + sigma * noise."""
        if context_noise is None:  # the context is clean for now
            context_noise = torch.zeros_like(sigma)
        s = sigma.view(-1, 1, 1, 1)
        total = s ** 2 + SIGMA_DATA ** 2
        c_skip = SIGMA_DATA ** 2 / total       # how much of the noisy input to keep
        c_out = s * SIGMA_DATA / total.sqrt()  # how much the network may change
        c_in = 1 / total.sqrt()                # brings the input to a normal size
        out = self.unet(torch.cat([c_in * x, context], dim=1), self.condition(sigma, action, context_noise))
        return c_skip * x + c_out * out.float()

    def loss(self, context, action, target, sigma=None):
        if sigma is None:  # log-normal: mostly medium noise, where there is most to learn
            sigma = (-1.2 + 1.2 * torch.randn(len(target), device=target.device)).exp()
        s = sigma.view(-1, 1, 1, 1)
        weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2  # every noise level counts equally
        noisy = target + s * torch.randn_like(target)
        return (weight * (self.denoise(noisy, sigma, context, action) - target) ** 2).mean()

    def predict(self, context, action):
        """context (B, 12, 64, 64) and action (B,) -> next frame (B, 3, 64, 64) in [-1, 1]."""
        noise = torch.randn_like(context[:, :3])
        denoise = lambda x, sigma: self.denoise(x, sigma, context, action)
        return sample(denoise, noise, self.sampling_steps, self.heun).clamp(-1, 1)
