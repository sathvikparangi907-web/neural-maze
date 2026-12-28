"""Sampling: turn noise into a frame, and let a model run on its own output."""
import torch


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


@torch.no_grad()
def rollout(model, context, actions):
    """Start from 4 real frames (B, 12, 64, 64), then feed the model its own frames.

    Yields the next frame (B, 3, 64, 64) in [-1, 1] for every column of actions (B, T).
    """
    for action in actions.T:
        frame = model.predict(context, action)
        context = torch.cat([context[:, 3:], frame], dim=1)  # drop the oldest frame
        yield frame
