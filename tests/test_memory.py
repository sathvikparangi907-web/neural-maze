"""Longer memory: 8 past frames up to 64 steps back, and the last 64 actions."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from model.dataset import FrameDataset
from model.edm import EDM
from sample import History, rollout
from tests.test_train import config, run
from train import add_memory, load_model

LONG = (64, 32, 16, 8, 3, 2, 1, 0)
SMALL = {"channels": [8, 8], "blocks": 1, "cond_dim": 16, "attention": []}


def to_bytes(t):
    return ((t + 1) * 127.5).round().to(torch.uint8).view(-1, 3, 64, 64).permute(0, 2, 3, 1).numpy()


def test_a_sample_reaches_64_steps_back_and_repeats_the_first_frame(tiny):
    data = FrameDataset(tiny[0], "train", tiny[1], history=LONG, past_actions=64)
    short = FrameDataset(tiny[0], "train", tiny[1])
    assert np.array_equal(data.index, short.index)  # the same samples, so the same training batches
    late = int(np.argmax(data.index - data.start >= 70))
    assert data.index[late] - data.start[late] >= 70
    for k in (0, 10, late):  # 3 frames, 13 frames and 70 frames after the start of an episode
        i, start = data.index[k], data.start[k]
        context, action, target = data[k]
        assert np.array_equal(to_bytes(context), data.frames[[max(i - o, start) for o in LONG]])
        assert np.array_equal(to_bytes(target)[0], data.frames[i + 1])
        assert action.tolist() == [data.actions[j] if j >= start else 0 for j in range(i - 64, i + 1)]


@pytest.mark.parametrize("past", [0, 64])
def test_playing_gives_the_model_the_same_input_as_training(tiny, past):
    """Real frames go through the play loop: from the 4 seed frames on, all inputs must match the dataset's."""
    data = FrameDataset(tiny[0], "train", tiny[1], history=LONG, past_actions=past)
    n = int((data.start == data.start[0]).sum())
    assert n > 66
    seen = []

    class Replay:
        history, past_actions = LONG, past

        def predict(self, context, action):
            seen.append((context, action))
            return data[len(seen) - 1][2][None]

    i = data.index[0]
    seed = FrameDataset(tiny[0], "train", tiny[1])[0][0][None]
    keys = torch.from_numpy(data.actions[i - 3 : i + n].astype(np.int64))[None]
    assert len(list(rollout(Replay(), seed, keys[:, :3], keys[:, 3:]))) == n
    for k, (context, action) in enumerate(seen):
        assert torch.equal(context[0], data[k][0]) and torch.equal(action[0], data[k][1])


def test_at_the_start_only_the_4_seed_frames_are_used():
    net = EDM(**SMALL, history=LONG)
    seed = torch.arange(4.0).repeat_interleave(3).view(1, 12, 1, 1).expand(1, 12, 64, 64)
    context, _ = History(net, seed, torch.zeros(1, 3, dtype=torch.long)).inputs(torch.tensor([1]))
    assert context[0, ::3, 0, 0].tolist() == [0, 0, 0, 0, 0, 1, 2, 3]  # t-3 is the first seed frame


def scramble(net):
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return net.eval()


def test_every_past_frame_and_every_past_action_can_change_the_output():
    torch.manual_seed(0)
    net = scramble(EDM(**SMALL, history=LONG, past_actions=64))
    x, sigma = torch.randn(1, 3, 64, 64), torch.ones(1)
    context, action = torch.randn(1, 24, 64, 64), torch.randint(5, (1, 65))
    before = net.denoise(x, sigma, context, action)
    for frame in range(8):
        other = context.clone()
        other[:, 3 * frame] += 1
        assert not torch.allclose(net.denoise(x, sigma, other, action), before)
    for a in range(65):
        other = action.clone()
        other[0, a] = (other[0, a] + 1) % 5
        assert not torch.equal(net.denoise(x, sigma, context, other), before), a


@pytest.mark.parametrize("past", [0, 64])
def test_new_inputs_start_with_no_effect(tiny, tmp_path, past):
    old = run(config(tiny, model="edm", model_args=SMALL, steps=3), tmp_path / "old")
    before = (tmp_path / "old/last.pt").read_bytes()
    extra = {"history": list(LONG)} | ({"past_actions": past} if past else {})
    new = run(config(tiny, model="edm", model_args=SMALL | extra, steps=3, init_from=str(tmp_path / "old/last.pt")),
              tmp_path / "new")  # already at step 3 of 3: saved without training
    assert new["step"] == 3
    for part in ("model", "ema"):
        a, b = EDM(**SMALL).eval(), EDM(**SMALL, **extra).eval()
        a.load_state_dict(old[part])
        b.load_state_dict(new[part])
        x, sigma, context = torch.randn(2, 3, 64, 64), torch.ones(2), torch.randn(2, 24, 64, 64)
        action = torch.randint(5, (2, 65))
        want = a.denoise(x, sigma, context[:, 12:], action[:, -1])
        assert torch.allclose(b.denoise(x, sigma, context, action if past else action[:, -1]), want, atol=1e-6)
    assert (tmp_path / "old/last.pt").read_bytes() == before


@pytest.mark.parametrize("past", [0, 64])
def test_the_new_inputs_learn_and_resume_is_exact(tiny, tmp_path, past):
    run(config(tiny, model="edm", model_args=SMALL, steps=3), tmp_path / "old")
    cfg = config(tiny, model="edm", model_args=SMALL | {"history": list(LONG), "past_actions": past}, steps=9,
                 init_from=str(tmp_path / "old/last.pt"))
    straight = run(cfg, tmp_path / "a")
    run(cfg | {"steps": 6}, tmp_path / "b")
    resumed = run(cfg, tmp_path / "b", resume=True)
    assert all(torch.equal(straight["ema"][k], resumed["ema"][k]) for k in straight["ema"])
    weight = straight["model"]["unet.inp.weight"]
    assert all(weight[:, 3 + 3 * f : 6 + 3 * f].abs().max() > 0 for f in range(8))
    if past:
        assert straight["model"]["past.4.weight"].abs().max() > 0


def test_the_two_configs_differ_from_the_context_noise_run_only_in_memory():
    noise, frames, actions = (yaml.safe_load(open(f"configs/{n}.yaml")) for n in ("edm_noise", "memory_frames", "memory_actions"))
    assert frames["model_args"].pop("history") == actions["model_args"].pop("history") == list(LONG)
    assert actions["model_args"].pop("past_actions") == 64
    assert noise | {"name": 0} == frames | {"name": 0} == actions | {"name": 0}


TRAINED = Path("checkpoints/edm/final.pt")


@pytest.mark.skipif(not TRAINED.exists(), reason="the checkpoint is not in git")
@pytest.mark.parametrize("name", ["memory_frames", "memory_actions"])
def test_both_models_start_with_the_same_output_as_the_trained_model(name):
    cfg = yaml.safe_load(open(f"configs/{name}.yaml"))
    assert cfg["init_from"] == str(TRAINED)
    old, new = load_model(TRAINED, "cpu"), EDM(**cfg["model_args"]).eval()
    saved = torch.load(TRAINED, weights_only=True)
    add_memory(saved, new)
    torch.manual_seed(0)
    context, action = torch.rand(4, 24, 64, 64) * 2 - 1, torch.randint(5, (4, 65))
    target, sigma, level = torch.rand(4, 3, 64, 64) * 2 - 1, torch.tensor([0.01, 0.3, 2.0, 80.0]), torch.tensor([0, 0, 0.1, 0.6])
    noisy = target + sigma.view(-1, 1, 1, 1) * torch.randn_like(target)
    keys = action if new.past_actions else action[:, -1]
    with torch.no_grad():
        for part in ("model", "ema"):  # the weights that are trained, and the smoothed ones that play
            new.load_state_dict(saved[part])
            old.load_state_dict(torch.load(TRAINED, weights_only=True)[part])
            want = old.denoise(noisy, sigma, context[:, 12:], action[:, -1], level)
            assert torch.allclose(new.denoise(noisy, sigma, context, keys, level), want, atol=1e-5)
            assert not torch.allclose(old.denoise(noisy, sigma, context[:, :12], action[:, -1], level), want, atol=1e-3)
