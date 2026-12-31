import math

import numpy as np
import pytest
import torch

from eval.ambiguity import Places, group_difference, with_past
from eval.metrics import first_lost
from eval.views import ViewLibrary, standing_points
from game.maps import MAZE
from game.maze_env import MazeEnv, render_fast
from model.dataset import FrameDataset
from sample import History


def places(points):
    return Places(ViewLibrary(points=points, device="cpu", workers=1))


def watch(pose, actions):
    env = MazeEnv()
    frames, states = [env.reset(pose)], [(env.x, env.y, env.angle)]
    for a in actions:
        frames.append(env.step(a)[0])
        states.append((env.x, env.y, env.angle))
    return np.stack(frames), np.array(states)


def test_moving_many_players_at_once_matches_the_game():
    rng, points = np.random.default_rng(0), standing_points()
    poses = np.array([(*points[i], rng.uniform(0, 6.28)) for i in rng.integers(len(points), size=60)])
    actions = rng.choice(5, size=25, p=[0.05, 0.5, 0.25, 0.1, 0.1])
    x, y, angle = torch.tensor(poses, dtype=torch.float64).T
    for a in actions:
        x, y, angle = Places.move(x, y, angle, a)
    truth = np.array([watch(p, actions)[1][-1] for p in poses])
    assert np.allclose(torch.stack([x, y], 1), truth[:, :2], atol=1e-6)
    assert np.allclose(angle.cos().numpy(), np.cos(truth[:, 2]), atol=1e-6)
    # The same with a different action for every player.
    own = rng.choice(5, size=(25, len(poses)))
    x, y, angle = torch.tensor(poses, dtype=torch.float64).T
    for a in torch.from_numpy(own):
        x, y, angle = Places.move(x, y, angle, a)
    truth = np.array([watch(p, k)[1][-1] for p, k in zip(poses, own.T)])
    assert np.allclose(torch.stack([x, y], 1), truth[:, :2], atol=1e-6)
    assert np.allclose(angle.cos().numpy(), np.cos(truth[:, 2]), atol=1e-6)


def test_a_plain_wall_fits_many_places_and_a_clear_view_only_one():
    # Two spots in the west corridor facing its plain wall, and one in the first room.
    here = places([(1.25, 6.45), (1.25, 8.45), (3.05, 1.55)])
    frames, states = watch((1.25, 6.45, math.pi), [0, 0, 0])
    ambiguous, cells = here.ambiguous(here.distances(frames), [0, 0, 0], states[-1])
    assert ambiguous and cells == 2
    frames, states = watch((3.05, 1.55, math.radians(30)), [0, 0, 0])
    ambiguous, cells = here.ambiguous(here.distances(frames), [0, 0, 0], states[-1])
    assert not ambiguous and cells == 1


def test_a_clear_frame_among_the_four_settles_it():
    # Turning away from a wall: the last frame alone would do, but so must any frame before it.
    here = places([(1.25, 6.45), (1.25, 8.45)])
    turns = [3, 3, 3]
    frames, states = watch((1.25, 6.45, math.radians(180 + 54)), turns)  # starts with a view down the corridor
    assert not here.ambiguous(here.distances(frames), turns, states[-1])[0]


def test_lost_means_staying_in_the_wrong_place():
    right = np.array([[1, 1, 0, 1, 0, 0, 0, 0, 0, 0], [1] * 10, [0] * 10], dtype=bool)
    assert first_lost(right, hold=5).tolist() == [4, -1, 0]


@pytest.mark.parametrize("past", [0, 64])
def test_a_fresh_start_gives_the_model_its_real_past_just_like_in_training(tiny, past):
    long = (64, 32, 16, 8, 3, 2, 1, 0)
    data = FrameDataset(tiny[0], "train", tiny[1], history=long, past_actions=past)

    class Model:
        history, past_actions = long, past

    first, n = data.start[0], int((data.start == data.start[0]).sum()) + 4
    frames, actions = data.frames[first : first + n][None], data.actions[first : first + n][None]
    for t in (0, 10, 63):  # the start of the 4 newest real frames: too little history, and enough
        seen, keys = with_past(frames, actions, np.array([0]), np.array([t]), steps=1)
        context = torch.from_numpy(seen).permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 127.5 - 1
        keys = torch.from_numpy(keys.astype(np.int64))
        got = History(Model(), context, keys[:, :-1]).inputs(keys[:, -1])
        want = data.batch(np.array([t]))
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_the_interval_draws_whole_episodes():
    episode, group = np.repeat(np.arange(40), 5), np.tile([True, True, False, False, False], 40)
    change = np.where(group, np.repeat([0.0, 1.0], 100), 0)  # half of the episodes change, only inside the group
    mean, low, high = group_difference(change, episode, group)
    assert mean == 0.5 and 0.30 < low < 0.40 and 0.60 < high < 0.70  # 40 episodes, not 80 separate points
    assert group_difference(change, episode, ~group) == (0, 0, 0)
    assert np.isclose(group_difference(change, episode, group, ~group)[0], 0.5)
