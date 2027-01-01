"""Training on the model's own pictures: the past must be exactly what the model would see while playing."""
import numpy as np
import pytest
import torch
import yaml

from model.dataset import FrameDataset
from sample import History
from tests.test_memory import LONG, SMALL
from tests.test_train import config, run
from train import own_pictures


@pytest.fixture
def data(tiny):
    return FrameDataset(tiny[0], "train", tiny[1], history=LONG, past_actions=64)


class Player:
    """Remembers what it is shown; answers with flat pictures 0.01, 0.02, ... or with the ones it is given."""
    history, past_actions = LONG, 64

    def __init__(self, answers=None):
        self.seen, self.answers = [], answers

    def predict(self, context, action):
        self.seen.append((context.clone(), action.clone()))
        n = len(self.seen)
        return self.answers[n - 1] if self.answers else torch.full((len(context), 3, 64, 64), 0.01 * n)


def late(data):
    return int(np.argmax(data.index - data.start >= 75))


@pytest.mark.parametrize("own", [1, 3, 8])
def test_a_player_that_draws_the_real_frames_gives_the_normal_batch(data, own):
    ks = np.array([0, 2, 5, 20, late(data)])  # some right after the start of an episode
    i, start = data.index[ks], data.start[ks]
    real = [torch.from_numpy(data.frames[np.maximum(i - own + n, start)]).permute(0, 3, 1, 2).float() / 127.5 - 1
            for n in range(1, own + 1)]
    for got, want in zip(own_pictures(Player(real), *data.read(ks, own), "cpu"), data.batch(ks)):
        assert torch.equal(got, want)


@pytest.mark.parametrize("own", [1, 3, 8])
def test_the_past_is_the_same_as_while_playing(data, own):
    """The play loop (History), started from the real past, must show the model the same inputs."""
    k = late(data)
    i = data.index[k]
    frames = lambda a, b: torch.from_numpy(np.array(data.frames[a:b])).permute(0, 3, 1, 2).float() / 127.5 - 1
    keys = torch.from_numpy(data.actions[i - own - 64 : i + 1].astype(np.int64))[None]
    playing, trained = Player(), Player()
    history = History(playing, frames(i - own - 64, i - own + 1).flatten(0, 1)[None], keys[:, :64])
    for action in keys[:, 64 : 64 + own].T:
        history.add(playing.predict(*history.inputs(action)), action)
    context, action, target = own_pictures(trained, *data.read(np.array([k]), own), "cpu")
    want_context, want_action = history.inputs(keys[:, -1])
    assert torch.equal(context, want_context) and torch.equal(action, want_action)
    assert torch.equal(target[0], frames(i + 1, i + 2)[0])
    for (c, a), (c2, a2) in zip(trained.seen, playing.seen, strict=True):
        assert torch.equal(c, c2) and torch.equal(a, a2)
    newest = context[0, ::3, 0, 0].flip(0)[: min(own, 4)]  # newest first
    assert torch.allclose(newest, 0.01 * torch.arange(own, own - len(newest), -1))


def test_the_first_4_frames_of_an_episode_stay_real(data):
    assert data.index[0] - data.start[0] == 3  # the newest frame is the 4th one
    context, _, _ = own_pictures(Player(), *data.read(np.array([0]), 8), "cpu")
    assert torch.equal(context, data.batch(np.array([0]))[0])


def test_pictures_that_drifted_away_from_the_real_game_are_not_used(data):
    ks = np.array([late(data), late(data) + 1])
    target = data.batch(ks)[2]
    real = torch.from_numpy(data.frames[data.index[ks]]).permute(0, 3, 1, 2).float() / 127.5 - 1
    answer = real + torch.tensor([0.05, 0.2]).view(2, 1, 1, 1)  # mean squared errors 0.0025 and 0.04
    context, _, got = own_pictures(Player([answer]), *data.read(ks, 1), "cpu", limit=0.01)
    assert torch.equal(context[0, -3:], answer[0]) and torch.equal(context[1], data.batch(ks)[0][1])
    assert torch.equal(got, target)


def tune(tiny, tmp_path, name, **changes):
    args = SMALL | {"history": list(LONG), "past_actions": 64, "context_noise_max": 0.7}
    return run(config(tiny, model="edm", model_args=args) | changes, tmp_path / name)


def test_resume_is_exact_and_own_pictures_change_the_training(tiny, tmp_path):
    same = lambda a, b: all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    normal = tune(tiny, tmp_path, "normal")
    own = tune(tiny, tmp_path, "own", own_pictures=3, own_limit=10.0, normal_steps=0.25)
    assert not same(normal, own)
    assert same(normal, tune(tiny, tmp_path, "all_normal", own_pictures=3, own_limit=10.0, normal_steps=1.0))  # same samples, same noise
    args = own["config"]
    run(args | {"steps": 3}, tmp_path / "b")
    resumed = run(args, tmp_path / "b", resume=True)
    assert same(own, resumed) and all(torch.equal(own["ema"][k], resumed["ema"][k]) for k in own["ema"])


def test_the_two_runs_differ_only_in_the_own_pictures():
    start, own, normal = (yaml.safe_load(open(f"configs/{n}.yaml")) for n in ("memory_actions", "own_pictures", "normal_more"))
    assert (own.pop("own_pictures"), own.pop("normal_steps"), own.pop("own_limit")) == (8, 0.25, 0.008)
    assert own | {"name": 0} == normal | {"name": 0}
    assert normal == start | {"name": "normal_more", "steps": start["steps"] + 25_000,
                              "init_from": "checkpoints/memory_actions/last.pt"}
