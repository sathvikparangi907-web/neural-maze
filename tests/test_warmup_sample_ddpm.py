import torch

from warmup.ddpm import DEV, T, alpha_bar
from warmup.sample_ddpm import sample


def test_a_perfect_noise_predictor_leads_back_to_the_clean_image():
    target = torch.linspace(-1, 1, 784, device=DEV).view(1, 1, 28, 28)

    def perfect_net(x, t, y):
        ab = alpha_bar[(t * T).round().long()].view(-1, 1, 1, 1)
        return (x - ab.sqrt() * target) / (1 - ab).sqrt()

    torch.manual_seed(0)
    out = sample(perfect_net, torch.tensor([7, 7], device=DEV))
    assert out.shape == (2, 1, 28, 28)
    assert (out - target).abs().max() < 1e-3
