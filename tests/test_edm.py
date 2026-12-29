import torch

from model.edm import SIGMA_DATA, EDM
from sample import karras_sigmas, sample


def small(**changes):
    torch.manual_seed(0)
    return EDM(**{"channels": (8, 8, 8), "blocks": 1, "cond_dim": 16, "attention": (2,)} | changes)


def scrambled(**changes):
    """Random weights everywhere: zero-initialised layers would hide the conditioning."""
    net = small(**changes)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return net


def inputs(n=2, size=64):
    return torch.randn(n, 3, size, size), torch.randn(n, 12, size, size), torch.arange(n) % 5


# --- preconditioning and loss

def test_at_tiny_sigma_the_output_is_almost_the_input():
    net, (x, context, action) = small(), inputs()
    net.unet.forward = lambda x, cond: torch.randn_like(x[:, :3])
    out = net.denoise(x, torch.full((2,), 1e-4), context, action)
    assert torch.allclose(out, x, atol=1e-2)


def test_at_huge_sigma_the_noisy_input_is_ignored():
    net, (x, context, action) = small(), inputs()
    net.unet.forward = lambda x, cond: torch.zeros_like(x[:, :3])
    out = net.denoise(80 * x, torch.full((2,), 80.0), context, action)
    assert out.abs().max() < 0.05


def test_an_untrained_network_scores_about_one_at_every_sigma():
    net, (x, context, action) = small(), inputs(64)
    net.unet.forward = lambda x, cond: torch.zeros_like(x[:, :3])
    for sigma in (0.01, 0.5, 20.0):
        loss = net.loss(context, action, SIGMA_DATA * x, sigma=torch.full((64,), sigma))
        assert abs(loss.item() - 1) < 0.05


def test_the_network_sees_15_channels_and_the_context_is_not_noisy():
    net, (x, context, action) = small(), inputs()
    seen = []
    net.unet.forward = lambda x, cond: seen.append(x) or torch.zeros_like(x[:, :3])
    net.loss(context, action, x)
    assert seen[0].shape == (2, 15, 64, 64)
    assert torch.equal(seen[0][:, 3:], context)


# --- conditioning

def test_action_sigma_context_and_context_noise_all_change_the_output():
    net, (x, context, _) = scrambled().eval(), inputs(1)
    call = lambda **kw: net.denoise(**{"x": x, "sigma": torch.tensor([0.5]), "context": context,
                                       "action": torch.tensor([3]), "context_noise": torch.tensor([0.0])} | kw)
    base = call()
    assert torch.equal(base, call(context_noise=None))  # 0 is the default
    for change in ({"action": torch.tensor([4])}, {"context": context.flip(1)}, {"context_noise": torch.tensor([0.5])}):
        assert not torch.allclose(base, call(**change)), change
    # sigma also changes the preconditioning, so look at the vector the network gets
    cond = lambda sigma: net.condition(torch.tensor([sigma]), torch.tensor([3]), torch.zeros(1))
    assert not torch.allclose(cond(0.5), cond(0.6))


def test_action_is_dropped_in_training_only():
    net = scrambled(action_dropout=1.0)
    cond = lambda a: net.condition(torch.tensor([0.5]), torch.tensor([a]), torch.zeros(1))
    assert torch.equal(cond(3), cond(4))
    net.eval()
    assert not torch.allclose(cond(3), cond(4))


def test_attention_lets_far_away_pixels_talk():
    def reach(attention):
        net = scrambled(channels=(8, 8), attention=attention).eval()
        net.requires_grad_(False)
        x = torch.zeros(1, 15, 64, 64, requires_grad=True)
        for m in net.modules():  # GroupNorm mixes the whole picture too, so take it out
            if isinstance(m, torch.nn.GroupNorm):
                m.forward = lambda x: x
        net.unet(x, torch.zeros(1, 16))[0, :, 0, 0].sum().backward()
        return x.grad[0, :, -1, -1].abs().sum().item()

    assert reach(()) == 0
    assert reach((1,)) > 0


# --- sampler

def test_schedule_falls_from_80_to_0002_and_ends_at_zero():
    s = karras_sigmas(10)
    assert len(s) == 11
    assert abs(s[0] - 80) < 1e-2 and abs(s[-2] - 0.002) < 1e-4 and s[-1] == 0
    assert (s[:-1] > s[1:]).all()
    assert karras_sigmas(1).tolist() == [80, 0]


def test_a_perfect_denoiser_lands_on_the_clean_image():
    target = torch.linspace(-1, 1, 3 * 64).view(1, 3, 8, 8)
    for heun in (False, True):
        for steps in (1, 2, 4):
            out = sample(lambda x, sigma: target.expand_as(x), torch.randn(2, 3, 8, 8), steps, heun)
            assert torch.allclose(out, target.expand_as(out), atol=1e-3)


def test_doubling_the_steps_halves_the_euler_error_and_quarters_the_heun_error():
    # For Gaussian data the best denoiser and the exact end point are known.
    calls = []

    def denoise(x, sigma):
        calls.append(sigma)
        return x * 0.25 / (0.25 + sigma.view(-1, 1, 1, 1) ** 2)

    noise = torch.randn(1, 3, 8, 8, dtype=torch.float64)
    exact = 80 * noise * (0.25 / (0.25 + 80 ** 2)) ** 0.5
    error = lambda steps, heun: (sample(denoise, noise, steps, heun) - exact).abs().max().item()
    assert 1.8 < error(40, False) / error(80, False) < 2.2
    assert 3.6 < error(40, True) / error(80, True) < 4.4
    for heun, count in ((False, 10), (True, 19)):  # Heun: one extra call per step, except the last
        calls.clear()
        error(10, heun)
        assert len(calls) == count


def test_predict_gives_a_frame_in_range():
    net, (_, context, action) = small(sampling_steps=2).eval(), inputs()
    out = net.predict(context, action)
    assert out.shape == (2, 3, 64, 64) and out.abs().max() <= 1


# --- context noise

def seen_by_the_network(net, n=4000):
    """What loss() hands to denoise(): the context, its noise level, and the clean context."""
    seen, context = {}, torch.zeros(n, 12, 2, 2)
    net.denoise = lambda x, sigma, context, action, context_noise: seen.update(c=context, level=context_noise) or x
    net.loss(context, torch.zeros(n, dtype=torch.long), torch.zeros(n, 3, 2, 2))
    return seen["c"], seen["level"]


def test_context_noise_is_off_30_percent_of_the_time_and_even_up_to_the_maximum():
    context, level = seen_by_the_network(small(context_noise_max=0.7))
    assert abs((level == 0).float().mean() - 0.3) < 0.03
    noisy = level[level > 0]
    assert noisy.max() <= 0.7 and abs(noisy.mean() - 0.35) < 0.02 and abs((noisy < 0.175).float().mean() - 0.25) < 0.03
    # the level given to the network is the level that was really added
    assert context[level == 0].abs().max() == 0
    high = level > 0.6
    assert abs(context[high].std() - level[high].square().mean().sqrt()) < 0.02


def test_without_context_noise_the_context_stays_clean():
    context, level = seen_by_the_network(small())
    assert level.abs().max() == 0 and context.abs().max() == 0


def test_context_noise_changes_nothing_else_about_a_training_step():
    # Both fine-tuned copies must see the same sigmas, target noise and hidden actions.
    def draws(maximum):
        net, seen = small(context_noise_max=maximum), {}
        real = net.condition
        net.condition = lambda sigma, action, level: seen.update(sigma=sigma) or real(sigma, action, level)
        net.unet.forward = lambda x, cond: seen.update(x=x[:, :3]) or torch.zeros_like(x[:, :3])
        torch.manual_seed(1)
        net.loss(torch.zeros(8, 12, 64, 64), torch.arange(8) % 5, torch.zeros(8, 3, 64, 64))
        return seen["sigma"], seen["x"], torch.rand(3)

    assert all(torch.equal(a, b) for a, b in zip(draws(0.0), draws(0.7)))


def test_play_noise_is_added_to_the_context_and_told_to_the_network():
    net, calls = small(sampling_steps=2).eval(), []
    net.denoise = lambda x, sigma, context, action, context_noise: calls.append((context, context_noise)) or x * 0
    context, action = torch.zeros(4, 12, 64, 64), torch.zeros(4, dtype=torch.long)
    net.predict(context, action)
    assert all(c.abs().max() == 0 and level.abs().max() == 0 for c, level in calls)
    calls.clear()
    net.play_noise = 0.2
    net.predict(context, action)
    assert all(abs(c.std() - 0.2) < 0.01 and torch.all(level == 0.2) for c, level in calls)
    assert torch.equal(calls[0][0], calls[1][0])  # one noisy context for the whole frame
