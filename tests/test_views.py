import math

import numpy as np
import pytest

from eval.views import DIRECTIONS, SPACING, VALID, ViewLibrary, right_place, standing_points
from game.maps import COLOURS, EXIT, MAZE
from game.maze_env import MazeEnv, render_fast


@pytest.fixture(scope="module")
def library():
    return ViewLibrary(points=[(1.5, 2.5), (3.05, 1.55), (8.05, 9.05), (10.5, 10.5)], device="cpu", workers=1)


def view(x, y, degrees):
    return render_fast(MAZE, x, y, math.radians(degrees))


def test_points_fill_the_maze_and_never_touch_a_wall():
    points, env = standing_points(), MazeEnv()
    assert not any(env._hits_wall(x, y) for x, y in points)
    assert {(int(y), int(x)) for x, y in points} == set(map(tuple, np.argwhere(np.isin(MAZE, (0, EXIT))).tolist()))
    assert np.isclose(sorted({x for x, _ in points})[1] - sorted({x for x, _ in points})[0], SPACING)


def test_a_library_view_is_found_at_its_own_pose(library):
    assert len(library.views) == 4 * DIRECTIONS
    d, cells, degrees = library.match(view(8.05, 9.05, 90)[None], np.array([[8.05, 9.05, math.radians(90)]])).T
    assert d[0] < 1e-6 and cells[0] < 1e-3 and degrees[0] < 1e-2


def test_a_real_view_from_elsewhere_is_valid_but_in_the_wrong_place(library):
    d, cells, degrees = library.match(view(8.05, 9.05, 90)[None], np.array([[1.5, 2.5, 0.0]])).T
    assert d[0] <= VALID and not right_place(cells, degrees)[0] and cells[0] > 5


def test_noise_is_not_a_valid_view(library):
    noise = np.random.default_rng(0).integers(0, 256, (1, 64, 64, 3), dtype=np.uint8)
    assert library.match(noise, np.array([[1.5, 2.5, 0.0]]))[0, 0] > VALID


def test_angles_wrap_around(library):
    _, _, degrees = library.match(view(1.5, 2.5, 0)[None], np.array([[1.5, 2.5, math.radians(359)]])).T
    assert degrees[0] == pytest.approx(1, abs=0.01)


def test_views_that_look_the_same_are_not_held_against_a_frame(library):
    # Inside the exit every direction looks the same, so any direction must be accepted.
    pink = np.full((1, 64, 64, 3), COLOURS[EXIT], dtype=np.uint8)
    for degrees_true in (0, 100, 250):
        _, cells, degrees = library.match(pink, np.array([[10.5, 10.5, math.radians(degrees_true)]])).T
        assert cells[0] < 1e-3 and degrees[0] <= 180 / DIRECTIONS + 0.01


def test_order_and_block_size_do_not_matter(library):
    frames = np.stack([view(1.5, 2.5, a) for a in (10, 100, 200)] + [view(8.0, 9.1, 33)])
    states = np.array([[1.5, 2.5, math.radians(10)]] * 4)
    both = library.match(frames, states)
    assert np.allclose(both, np.concatenate([library.match(f[None], s[None]) for f, s in zip(frames, states)]), atol=1e-5)
