import numpy as np
import pytest

from data import bots
from data.bots import BOTS, find_path, pick_cell, random_pose
from game.maps import EXIT, FLOOR, MAZE
from game.maze_env import FORWARD, LEFT, RIGHT, TURNS_PER_CIRCLE, MazeEnv


def play(name, steps, seed=0):
    """Run one bot; returns its env, bot, actions and the cells it visited."""
    env, rng = MazeEnv(), np.random.default_rng(seed)
    env.reset(random_pose(MAZE, rng))
    bot, actions, cells = BOTS[name](env, rng), [], set()
    for _ in range(steps):
        actions.append(bot.act())
        _, done = env.step(actions[-1])
        cells.add((int(env.y), int(env.x)))
        if done:
            break
    return env, bot, actions, cells


def test_paths_are_connected_and_only_enter_the_exit_as_the_goal():
    goal = tuple(np.argwhere(MAZE == EXIT)[0])
    path = find_path(MAZE, (2, 1), goal)
    for a, b in zip([(2, 1)] + path, path):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    assert path[-1] == goal and all(MAZE[c] == FLOOR for c in path[:-1])


def test_pick_cell_takes_the_least_visited_floor_cell():
    visits = np.full(MAZE.shape, 5)
    visits[0, 0] = 0  # a wall: must be ignored
    visits[9, 4] = visits[2, 1] = 2
    rng = np.random.default_rng(0)
    assert {pick_cell(MAZE, rng, visits) for _ in range(50)} == {(9, 4), (2, 1)}
    assert {pick_cell(MAZE, rng, visits, not_this=(9, 4)) for _ in range(20)} == {(2, 1)}


def test_random_start_poses_are_valid_and_cover_all_floor_cells():
    rng, env = np.random.default_rng(0), MazeEnv()
    cells = set()
    for _ in range(1500):
        x, y, angle = random_pose(MAZE, rng)
        env.reset((x, y, angle))  # raises if too close to a wall
        cells.add((int(y), int(x)))
    assert len(cells) == (MAZE == FLOOR).sum()


@pytest.mark.parametrize("name", BOTS)
def test_one_action_in_ten_is_random(name, monkeypatch):
    env, rng = MazeEnv(), np.random.default_rng(0)
    env.reset()
    bot = BOTS[name](env, rng)
    monkeypatch.setattr(bot, "choose", lambda: -1)  # anything else must be a random action
    actions = np.array([bot.act() for _ in range(5000)])
    assert np.mean(actions != -1) == pytest.approx(0.10, abs=0.015)
    assert set(actions) == {-1, 0, 1, 2, 3, 4}


def test_sticky_random_holds_actions_for_1_to_10_steps(monkeypatch):
    monkeypatch.setattr(bots, "RANDOM_SHARE", 0)
    env = MazeEnv()
    env.reset()
    bot = BOTS["sticky"](env, np.random.default_rng(0))
    actions = np.array([bot.choose() for _ in range(5000)])
    assert np.mean(actions[1:] == actions[:-1]) > 0.7
    assert np.bincount(actions, minlength=5).min() > 700


def test_exit_seeker_finds_the_exit_from_every_cell():
    for seed in range(40):
        env, _, _, _ = play("exit", 700, seed)
        assert env.at_exit, seed


def test_explorer_keeps_finding_new_places():
    visited = set().union(*(play("explorer", 2000, seed)[3] for seed in range(5)))
    assert len(visited) > 50


def test_spinner_turns_a_full_circle_one_way(monkeypatch):
    monkeypatch.setattr(bots, "RANDOM_SHARE", 0)
    _, _, actions, _ = play("spinner", 1500)
    runs, current = [], 0
    for a, b in zip([None] + actions, actions):
        current = current + 1 if a == b and b in (LEFT, RIGHT) else int(b in (LEFT, RIGHT))
        runs.append(current)
    assert max(runs) >= TURNS_PER_CIRCLE


@pytest.mark.parametrize("name", ["explorer", "spinner", "exit"])
def test_a_stuck_bot_gets_a_new_target_after_30_blocked_steps(name, monkeypatch):
    monkeypatch.setattr(bots, "RANDOM_SHARE", 0)
    env = MazeEnv()
    env.reset()
    bot = BOTS[name](env, np.random.default_rng(0))
    env._hits_wall = lambda x, y: True  # the player can turn but never move
    walks, asked_at = [], []
    real = bot.new_path
    monkeypatch.setattr(bot, "new_path", lambda stuck: asked_at.append((stuck, sum(walks))) or real(stuck))
    while len(asked_at) < 2 and len(walks) < 200:
        action = bot.act()
        env.step(action)
        walks.append(action == FORWARD)
    assert asked_at == [(False, 0), (True, 30)]
