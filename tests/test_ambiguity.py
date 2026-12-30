import math

import numpy as np
import torch

from eval.ambiguity import Places, first_lost
from eval.views import ViewLibrary, standing_points
from game.maps import MAZE
from game.maze_env import MazeEnv, render_fast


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
