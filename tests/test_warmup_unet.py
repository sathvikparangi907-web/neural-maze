import torch

from warmup.unet import UNet


def test_output_has_the_same_shape_as_the_input():
    x = torch.randn(2, 1, 28, 28)
    assert UNet()(x, torch.rand(2), torch.tensor([3, 7])).shape == x.shape


def test_noise_level_changes_the_output():
    net, x, y = UNet(), torch.randn(1, 1, 28, 28), torch.tensor([7])
    assert not torch.allclose(net(x, torch.tensor([0.1]), y), net(x, torch.tensor([0.9]), y))


def test_digit_label_changes_the_output():
    net, x, t = UNet(), torch.randn(1, 1, 28, 28), torch.tensor([0.5])
    assert not torch.allclose(net(x, t, torch.tensor([1])), net(x, t, torch.tensor([7])))


def test_every_parameter_gets_a_gradient():
    net = UNet()
    net(torch.randn(2, 1, 28, 28), torch.rand(2), torch.tensor([3, 7])).square().mean().backward()
    unused = [name for name, p in net.named_parameters() if p.grad is None]
    assert unused == []
