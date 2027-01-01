import math

import numpy as np
import pytest

from eval.ambiguity import Places
from eval.logic_tests import (EVERY, LAP, LOOP, MORE_STARTS, STARTS, TESTS, WALK, broken_stretch, centre_colour, exit_step, same_place)
from eval.views import ViewLibrary, standing_points
from game.maps import EXIT, MAZE
from game.maze_env import BACK, FORWARD, LEFT, RIGHT, MazeEnv
from play_neural import looks_like_exit


@pytest.fixture(scope="module")
def cases():
    return {name: make(np.random.default_rng(0)) for name, make in TESTS.items()}


def test_every_test_has_enough_different_starts(cases):
    for name, case in cases.items():
        starts, every = (MORE_STARTS, EVERY) if name in ("circle", "u-turn") else (STARTS, 1)
        assert len({p[:2] for p in case.poses}) == len(case.poses) == len(case.keys) == starts and case.every == every
        assert case.frames.shape[:2] == case.states.shape[:2] == (starts, case.keys.shape[1] // every + 1)


def test_the_circle_comes_back_to_the_same_view(cases):
    frames, keys = cases["circle"].frames, cases["circle"].keys
    lap = LAP // EVERY
    assert frames.shape[1] == 2 * lap + 1 and (frames[:, : lap + 1] == frames[:, lap:]).all()
    assert {LEFT, RIGHT} == set(keys.ravel()) and all(len(set(k)) == 1 for k in keys)


def test_the_u_turn_walks_away_and_back_without_touching_a_wall(cases):
    c = cases["u-turn"]
    away = np.linalg.norm(c.states[:, WALK // EVERY, :2] - c.states[:, 0, :2], axis=1)
    assert np.allclose(away, WALK * 0.12) and c.keys.shape[1] == 600
    for step in (LOOP - 40, LOOP, 2 * LOOP, 5 * LOOP):
        assert np.allclose(c.states[:, step // EVERY, :2], c.states[:, 0, :2])
    assert np.abs(c.frames[:, 0].astype(int) - c.frames[:, LOOP // EVERY]).mean() < 1  # 1e-16 can move one edge by a pixel


def test_the_wall_stops_the_player_until_it_walks_back(cases):
    c = cases["wall"]
    for state, keys, n in zip(c.states, c.keys, c.when):
        assert (keys[: n + 30] == FORWARD).all() and (keys[n + 30 : n + 40] == BACK).all()
        assert np.allclose(state[n : n + 31, :2], state[n, :2]) and not np.allclose(state[n - 1, :2], state[n, :2])
        assert np.isclose(np.linalg.norm(state[n + 40, :2] - state[n, :2]), 1.2)


def test_the_colour_test_has_5_walls_of_every_colour_and_turns_away_from_them(cases):
    c = cases["colour"]
    seen = np.array([[centre_colour(f) for f in frames[[0, 20, 60]]] for frames in c.frames])
    assert np.bincount(seen[:, 0]).tolist() == [0, 5, 5, 5, 5] and (seen == seen[:, :1]).all()
    assert np.allclose(np.abs(c.states[:, 40, 2] - c.states[:, 0, 2]) % math.pi, math.pi / 2)


def test_no_colour_in_a_grey_or_mixed_picture():
    assert centre_colour(np.full((64, 64, 3), 90, dtype=np.uint8)) == 0


def test_the_exit_is_reached_when_expected(cases):
    c = cases["exit"]
    inside = np.array([[MAZE[int(y), int(x)] == EXIT for x, y, _ in states[1:]].index(True) + 1 for states in c.states])
    assert (c.when >= 10).all() and (c.when <= inside).all() and (inside - c.when <= 5).all()
    assert all(looks_like_exit(f) for frames, n in zip(c.frames, c.when) for f in frames[n : n + 30])
    assert all(exit_step(f) is None for name in ("circle", "u-turn", "wall", "colour") for f in cases[name].frames)


def test_longest_run_of_broken_pictures():
    ok = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 0, 1], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]], dtype=bool)
    assert broken_stretch(ok).tolist() == [0, 2, 3, 5]


def test_same_place_needs_two_good_pictures_of_nearby_poses():
    room = [p for p in standing_points() if p[0] < 5 and p[1] < 4]
    places, env = Places(ViewLibrary(points=room, device="cpu", workers=4)), MazeEnv()
    look = lambda x, y, degrees: env.reset((x, y, math.radians(degrees)))
    here = look(2.05, 1.75, 10)
    noise = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    others = [here, look(2.35, 1.75, 1), look(2.05, 1.75, 40), look(3.85, 2.85, 200), noise]
    assert same_place(places, np.stack([here] * 5), np.stack(others)).tolist() == [True, True, False, False, False]
