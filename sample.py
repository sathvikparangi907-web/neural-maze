"""Sampling: turn noise into a frame, and let a model run on its own output."""
from collections import deque

import torch

from model.dataset import HISTORY


def karras_sigmas(steps, sigma_max=80.0, sigma_min=0.002, rho=7, device="cpu"):
    """Noise levels to visit: big jumps at high noise, small ones near the end, then 0."""
    ramp = torch.linspace(0, 1, steps, device=device, dtype=torch.float64)
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return torch.cat([(hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1)]).float()


@torch.no_grad()
def sample(denoise, noise, steps, heun=False):
    """Follow the noise levels down to a clean picture. denoise(x, sigma) estimates that picture.

    Euler: one network call per step. Heun: a second call checks the slope at the end of
    the step and uses the average, except in the last step.
    """
    sigmas = karras_sigmas(steps, device=noise.device)
    slope_at = lambda x, sigma: (x - denoise(x, sigma.expand(len(x)))) / sigma  # direction of the noise
    x = sigmas[0] * noise
    for i in range(steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        slope = slope_at(x, sigma)
        x_next = x + (sigma_next - sigma) * slope
        if heun and i < steps - 1:
            slope = (slope + slope_at(x_next, sigma_next)) / 2
            x_next = x + (sigma_next - sigma) * slope
        x = x_next
    return x


class History:
    """The past frames and actions while playing, handed to the model just like in training.

    context: the 4 real frames at the start (B, 12, 64, 64). before: the 3 actions between them (B, 3).
    """

    def __init__(self, model, context, before):
        self.offsets, past = getattr(model, "history", HISTORY), getattr(model, "past_actions", 0)
        self.frames = deque(context.split(3, dim=1), maxlen=max(self.offsets) + 1)
        self.actions = deque([torch.zeros_like(before[:, 0])] * past + list(before.T), maxlen=past)

    def inputs(self, action):
        newest = len(self.frames) - 1  # too little history: repeat the first frame
        context = torch.cat([self.frames[max(newest - o, 0)] for o in self.offsets], dim=1)
        return context, torch.stack([*self.actions, action], dim=1) if self.actions else action

    def add(self, frame, action):
        self.frames.append(frame)
        self.actions.append(action)


@torch.no_grad()
def rollout(model, context, before, actions):
    """Start from 4 real frames and the 3 actions between them, then feed the model its own frames.

    Yields the next frame (B, 3, 64, 64) in [-1, 1] for every column of actions (B, T).
    """
    history = History(model, context, before)
    for action in actions.T:
        frame = model.predict(*history.inputs(action))
        history.add(frame, action)
        yield frame
