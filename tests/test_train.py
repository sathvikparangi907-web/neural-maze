import numpy as np
import pytest
import torch

from model.baseline import Baseline
from model.dataset import FrameDataset
from model.edm import EDM
from sample import rollout
from train import average_loss, load_model, train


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


@pytest.mark.parametrize("model", ["baseline", "edm"])
def test_resume_continues_exactly_where_it_stopped(tiny, tmp_path, model):
    straight = run(config(tiny, model=model), tmp_path / "a")
    run(config(tiny, model=model, steps=3), tmp_path / "b")
    resumed = run(config(tiny, model=model), tmp_path / "b", resume=True)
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
    class AddOne:  # next frame = last frame + 0.1 per action number, so errors would show up at once
        def predict(self, context, action):
            assert context.shape == (2, 12, 64, 64)
            return context[:, 9:12] + 0.1 * action.view(-1, 1, 1, 1)

    context = torch.full((2, 12, 64, 64), -1.0)
    frames = torch.stack(list(rollout(AddOne(), context, torch.zeros(2, 3, dtype=torch.long), torch.tensor([[1, 2, 3], [0, 0, 1]]))), 1)
    assert frames.shape == (2, 3, 3, 64, 64)
    assert torch.allclose(frames[:, :, 0, 0, 0], torch.tensor([[-0.9, -0.7, -0.4], [-1, -1, -0.9]]))


@pytest.mark.parametrize("model", ["baseline", "edm"])
def test_fine_tuning_carries_on_from_another_checkpoint_and_leaves_it_alone(tiny, tmp_path, model):
    straight = run(config(tiny, model=model), tmp_path / "a")
    run(config(tiny, model=model, steps=3), tmp_path / "b")
    before = (tmp_path / "b" / "last.pt").read_bytes()
    tuned = run(config(tiny, model=model, init_from=str(tmp_path / "b" / "last.pt")), tmp_path / "c")
    assert tuned["step"] == 6
    assert all(torch.equal(straight["ema"][k], tuned["ema"][k]) for k in straight["ema"])
    assert (tmp_path / "b" / "last.pt").read_bytes() == before


def test_validation_noise_is_the_same_every_time(tiny):
    data = FrameDataset(tiny[0], "train", tiny[1])
    net = EDM(channels=(8, 8), blocks=1, cond_dim=16, attention=()).eval()
    ks = np.arange(16)
    assert average_loss(net, data, ks, "cpu") == average_loss(net, data, ks, "cpu")
