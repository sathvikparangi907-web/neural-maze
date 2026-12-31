import math

import numpy as np
import torch

from eval.ambiguity import Places
from eval.smooth import BROKEN, SMOOTH, WRONG, smooth
from eval.views import ViewLibrary, standing_points
from game.maze_env import BACK, FORWARD, LEFT, NONE, RIGHT, MazeEnv

ROOM = [p for p in standing_points() if p[0] < 5 and p[1] < 4]  # the first room only: quick


def watch(pose, actions, every=10):
    env = MazeEnv()
    frames = [env.reset(pose)] + [env.step(a)[0] for a in actions]
    return np.stack(frames[::every])


def test_real_movement_is_smooth_and_the_wrong_kinds_are_not():
    places = Places(ViewLibrary(points=ROOM, device="cpu", workers=4))
    keys = [RIGHT] * 10 + [FORWARD] * 10 + [NONE] * 10 + [LEFT] * 10 + [BACK] * 10
    start = (2.05, 1.75, math.radians(10))
    real = watch(start, keys)
    assert smooth(places, real, keys).tolist() == [SMOOTH] * 5

    frozen = np.repeat(real[:1], 6, 0)  # right only while no key is pressed
    assert smooth(places, frozen, keys).tolist() == [WRONG, WRONG, SMOOTH, WRONG, WRONG]
    swapped = [{LEFT: RIGHT, RIGHT: LEFT, FORWARD: BACK, BACK: FORWARD}.get(k, k) for k in keys]
    assert smooth(places, real, swapped).tolist() == [WRONG, WRONG, SMOOTH, WRONG, WRONG]

    jump = real.copy()  # from picture 3 on, the same keys from another place
    jump[3:] = watch((3.85, 2.85, math.radians(200)), keys)[3:]
    assert smooth(places, jump, keys).tolist() == [SMOOTH, SMOOTH, WRONG, SMOOTH, SMOOTH]

    noisy = real.copy()
    noisy[2] = np.random.default_rng(0).integers(0, 255, (64, 64, 3))  # not a view of the maze at all
    assert smooth(places, noisy, keys).tolist() == [SMOOTH, BROKEN, BROKEN, SMOOTH, SMOOTH]


def test_turning_past_north_and_walking_into_a_wall_are_smooth():
    places = Places(ViewLibrary(points=ROOM, device="cpu", workers=4))
    keys = [LEFT] * 10 + [FORWARD] * 40  # from 10 degrees to 325, then into the wall and along it
    assert smooth(places, watch((2.05, 1.75, math.radians(10)), keys), keys).tolist() == [SMOOTH] * 5
