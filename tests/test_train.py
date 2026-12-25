import torch

from model.baseline import Baseline
from sample import rollout
from train import load_model, train


def config(tiny, **changes):
    return {"name": "test", "model": "baseline", "model_args": {"channels": [8, 8], "blocks": 1, "cond_dim": 16},
            "data": str(tiny[0]), "splits": str(tiny[1]), "steps": 6, "batch": 4, "lr": 1e-3, "seed": 0,
            "ema": 0.9, "log_every": 2, "val_every": 3, "val_samples": 16, "ckpt_minutes": 30} | changes


def run(cfg, folder, **kw):
    train(cfg, folder, device="cpu", wandb_mode="disabled", **kw)
    return torch.load(folder / "last.pt", weights_only=True)


def test_baseline_output_shape_and_range():
    net = Baseline(channels=(8, 8), blocks=1, cond_dim=16)
    out = net.predict(torch.randn(2, 12, 64, 64), torch.tensor([0, 4]))
    assert out.shape == (2, 3, 64, 64) and out.abs().max() <= 1


def test_baseline_uses_the_action():
    net = Baseline(channels=(8, 8), blocks=1, cond_dim=16)
    for p in net.parameters():  # zero-initialised layers would hide the action
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(1, 12, 64, 64)
    assert not torch.allclose(net.predict(x, torch.tensor([3])), net.predict(x, torch.tensor([4])))


def test_checkpoint_holds_everything_and_loads_the_ema_weights(tiny, tmp_path):
    saved = run(config(tiny), tmp_path)
    assert saved["step"] == 6 and {"model", "ema", "opt", "config"} <= set(saved)
    net = load_model(tmp_path / "last.pt", "cpu")
    assert all(torch.equal(v, saved["ema"][k]) for k, v in net.state_dict().items())
    assert not net.training


def test_resume_continues_exactly_where_it_stopped(tiny, tmp_path):
    straight = run(config(tiny), tmp_path / "a")
    run(config(tiny, steps=3), tmp_path / "b")
    resumed = run(config(tiny), tmp_path / "b", resume=True)
    assert resumed["step"] == 6
    for key in ("model", "ema"):
        assert all(torch.equal(straight[key][k], resumed[key][k]) for k in straight[key])


def test_starting_over_does_not_silently_overwrite_a_checkpoint(tiny, tmp_path):
    run(config(tiny, steps=2), tmp_path)
    try:
        run(config(tiny, steps=2), tmp_path)
    except FileExistsError:
        return
    raise AssertionError("an existing checkpoint was overwritten")


def test_rollout_feeds_the_model_its_own_frames():
    class AddOne:  # next frame = last frame + 0.1, so errors would show up at once
        def predict(self, context, action):
            assert context.shape == (1, 12, 64, 64)
            return context[:, 9:12] + 0.1

    context = torch.full((12, 64, 64), -1.0)
    frames = rollout(AddOne(), context, torch.tensor([1, 2, 3]))
    assert frames.shape == (3, 3, 64, 64)
    assert torch.allclose(frames[:, 0, 0, 0], torch.tensor([-0.9, -0.8, -0.7]))
