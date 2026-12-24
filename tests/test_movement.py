import math

import numpy as np
import pytest

from game.maps import COLOURS, EXIT, FLOOR, MAZE, START, parse_map
from game.maze_env import (BACK, FORWARD, LEFT, MARGIN, MAX_STEPS, NONE, RIGHT, STEP_SIZE,
                           TURN_DEGREES, TURNS_PER_CIRCLE, MazeEnv, render, render_fast)
from tests.poses import POSES

ROOM = parse_map(["11111", "1...2", "1...2", "1...2", "33333"])
EXIT_HALL = parse_map(["11111", "1..E1", "11111"])


def random_poses(count, seed=0):
    rng = np.random.default_rng(seed)
    cells = np.argwhere(MAZE == FLOOR)
    for _ in range(count):
        row, col = cells[rng.integers(len(cells))]
        yield (col + rng.uniform(MARGIN, 1 - MARGIN), row + rng.uniform(MARGIN, 1 - MARGIN),
               rng.uniform(0, 2 * math.pi))


# --- actions ---

def test_speeds_match_the_spec():
    assert (TURN_DEGREES, TURNS_PER_CIRCLE, STEP_SIZE) == (4.5, 80, 0.12)


def test_reset_goes_to_the_start_and_returns_a_frame():
    env = MazeEnv()
    env.reset()
    env.step(FORWARD)
    frame = env.reset()
    assert (env.x, env.y, env.angle) == START
    assert np.array_equal(frame, render(MAZE, *START))


def test_forward_and_back_follow_the_heading():
    env = MazeEnv(ROOM)
    env.reset((2.0, 2.5, 0.0))
    env.step(FORWARD)
    assert (env.x, env.y) == pytest.approx((2.0 + STEP_SIZE, 2.5))
    env.step(BACK)
    assert (env.x, env.y) == pytest.approx((2.0, 2.5))


def test_none_changes_nothing():
    env = MazeEnv(ROOM)
    env.reset((2.0, 2.5, 1.0))
    env.step(NONE)
    assert (env.x, env.y, env.angle) == (2.0, 2.5, 1.0)


def test_left_and_right_turn_the_correct_way():
    env = MazeEnv(ROOM)
    env.reset((2.5, 2.5, 1.0))
    env.step(RIGHT)
    assert env.angle == pytest.approx(1.0 + math.radians(TURN_DEGREES))
    env.step(LEFT)
    env.step(LEFT)
    assert env.angle == pytest.approx(1.0 - math.radians(TURN_DEGREES))


@pytest.mark.parametrize("turn", [LEFT, RIGHT])
def test_a_full_circle_comes_back_to_the_same_angle_and_picture(turn):
    env = MazeEnv(ROOM)
    first = env.reset((2.5, 2.5, 0.7))
    for _ in range(TURNS_PER_CIRCLE):
        frame, _ = env.step(turn)
    assert env.angle == pytest.approx(0.7, abs=1e-12)
    assert np.array_equal(frame, first)


def test_bad_action_and_bad_start_are_rejected():
    env = MazeEnv(ROOM)
    with pytest.raises(ValueError):
        env.step(5)
    with pytest.raises(ValueError):
        env.reset((0.5, 0.5, 0.0))  # inside a wall


# --- collision ---

def test_walking_into_a_wall_stops_just_before_it():
    env = MazeEnv(ROOM)
    env.reset((2.5, 2.5, 0.0))
    for _ in range(50):
        env.step(FORWARD)
    assert 4 - MARGIN - STEP_SIZE <= env.x <= 4 - MARGIN


def test_player_slides_along_a_wall():
    env = MazeEnv(ROOM)
    env.reset((3.75, 1.5, math.pi / 4))  # touching the east wall, heading south-east
    env.step(FORWARD)
    assert env.x == 3.75
    assert env.y == pytest.approx(1.5 + STEP_SIZE * math.sin(math.pi / 4))


def test_player_never_gets_inside_a_wall_or_its_margin():
    env, rng = MazeEnv(), np.random.default_rng(0)
    for pose in random_poses(40):
        env.reset(pose)
        for action in rng.choice([FORWARD, FORWARD, FORWARD, BACK, LEFT, RIGHT], size=150):
            _, done = env.step(int(action))
            for dx in (-MARGIN, MARGIN):
                for dy in (-MARGIN, MARGIN):
                    assert MAZE[int(env.y + dy), int(env.x + dx)] in (FLOOR, EXIT)
            if done:
                break


# --- end of an episode ---

def test_reaching_the_exit_ends_the_episode():
    env = MazeEnv(EXIT_HALL)
    env.reset((2.5, 1.5, 0.0))
    done = [env.step(FORWARD)[1] for _ in range(5)]
    assert done == [False, False, False, False, True]  # crosses x = 3 on the 5th step
    assert env.at_exit


def test_the_final_frame_at_the_exit_is_entirely_the_exit_colour():
    env = MazeEnv(EXIT_HALL)
    frame, done = env.reset((2.5, 1.5, 0.0)), False
    while not done:
        assert (frame != COLOURS[EXIT]).any()  # not before the player is inside
        frame, done = env.step(FORWARD)
    assert (frame == COLOURS[EXIT]).all()


@pytest.mark.parametrize("draw", [render, render_fast])
def test_both_renderers_fill_the_screen_inside_the_exit(draw):
    row, col = np.argwhere(MAZE == EXIT)[0]
    for angle in (0.0, 1.0, 4.0):
        frame = draw(MAZE, col + 0.3, row + 0.6, angle)
        assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8
        assert (frame == COLOURS[EXIT]).all()


def test_episode_stops_after_2000_steps_and_reset_starts_a_new_one():
    env = MazeEnv(ROOM)
    env.reset((2.5, 2.5, 0.0))
    done = [env.step(NONE)[1] for _ in range(MAX_STEPS)]
    assert MAX_STEPS == 2000 and done.index(True) == 1999
    assert not env.at_exit
    env.reset((2.5, 2.5, 0.0))
    assert env.step(NONE)[1] is False


# --- fast renderer ---

def test_fast_renderer_draws_exactly_the_same_pictures():
    poses = list(random_poses(100))
    poses += [(x, y, math.radians(d)) for x, y, d in POSES.values()]
    poses += [(1.5, 2.5, k * math.pi / 2) for k in range(4)]  # looking straight along the grid
    for pose in poses:
        assert np.array_equal(render(MAZE, *pose), render_fast(MAZE, *pose)), pose
