import torch

from warmup.edm import DEV, SIGMA_DATA, denoise, edm_loss, karras_sigmas, sample

Y = torch.tensor([3, 7], device=DEV)


def random_net(x, c_noise, y):
    return torch.randn_like(x)


def test_at_tiny_sigma_the_output_is_almost_the_input():
    x = torch.randn(2, 1, 28, 28, device=DEV)
    out = denoise(random_net, x, torch.full((2,), 1e-4, device=DEV), Y)
    assert torch.allclose(out, x, atol=1e-2)


def test_at_huge_sigma_the_noisy_input_is_ignored():
    x = 80 * torch.randn(2, 1, 28, 28, device=DEV)
    out = denoise(lambda x, c, y: torch.zeros_like(x), x, torch.full((2,), 80.0, device=DEV), Y)
    assert out.abs().max() < 0.05


def test_loss_weight_makes_an_untrained_network_score_about_one_at_every_sigma():
    # Data with the std EDM assumes + a network that outputs 0 -> weighted loss of 1.
    x = SIGMA_DATA * torch.randn(512, 1, 28, 28, device=DEV)
    y = torch.zeros(512, dtype=torch.long, device=DEV)
    for sigma in (0.01, 0.5, 20.0):
        s = torch.full((512,), sigma, device=DEV)
        loss = edm_loss(lambda x, c, y: torch.zeros_like(x), x, y, sigma=s)
        assert abs(loss.item() - 1) < 0.05


def test_schedule_falls_from_80_to_0002_and_ends_at_zero():
    s = karras_sigmas(10)
    assert len(s) == 11
    assert abs(s[0] - 80) < 1e-2 and abs(s[-2] - 0.002) < 1e-4 and s[-1] == 0
    assert (s[:-1] > s[1:]).all()


def test_euler_sampler_with_a_perfect_denoiser_lands_on_the_clean_image():
    target = torch.linspace(-1, 1, 784, device=DEV).view(1, 1, 28, 28)

    def perfect_net(x_in, c_noise, y):  # inverts the preconditioning
        s = (4 * c_noise).exp().view(-1, 1, 1, 1)
        total = s ** 2 + SIGMA_DATA ** 2
        return (target - SIGMA_DATA ** 2 / total * x_in * total.sqrt()) / (s * SIGMA_DATA / total.sqrt())

    out = sample(perfect_net, Y, steps=4, noise=torch.randn(2, 1, 28, 28, device=DEV))
    assert torch.allclose(out, target.expand_as(out), atol=1e-2)
