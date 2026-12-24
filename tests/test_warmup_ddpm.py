import torch

from warmup.ddpm import DEV, T, add_noise


def noised(t):
    torch.manual_seed(0)
    x, noise = torch.full((1, 1, 28, 28), 0.5, device=DEV), torch.randn(1, 1, 28, 28, device=DEV)
    return x, noise, add_noise(x, noise, torch.tensor([t], device=DEV))


def test_first_step_is_almost_the_clean_image():
    x, _, out = noised(0)
    assert (out - x).abs().max() < 0.05


def test_last_step_is_almost_pure_noise():
    _, noise, out = noised(T - 1)
    assert (out - noise).abs().max() < 0.05


def test_noising_keeps_unit_variance():
    x, noise = torch.randn(2, 64, 1, 28, 28, device=DEV)
    out = add_noise(x, noise, torch.full((64,), T // 4, device=DEV))
    assert abs(out.std().item() - 1) < 0.02
