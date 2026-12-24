import os
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"  # no window needed

import numpy as np
import pygame
import pytest

from game import play_real
from game.maze_env import BACK, FORWARD, LEFT, NONE, RIGHT, MazeEnv, render
from game.play_real import MINIMAP, WINDOW, choose_action, draw


@pytest.mark.parametrize("keys, action", [
    ([], NONE), ([pygame.K_w], FORWARD), ([pygame.K_UP], FORWARD), ([pygame.K_s], BACK),
    ([pygame.K_DOWN], BACK), ([pygame.K_a], LEFT), ([pygame.K_LEFT], LEFT),
    ([pygame.K_d], RIGHT), ([pygame.K_RIGHT], RIGHT), ([pygame.K_w, pygame.K_a], LEFT)])
def test_keys_map_to_actions(keys, action):
    assert choose_action(set(keys)) == action


def test_minimap_is_in_the_window_but_never_in_the_frame():
    pygame.init()
    screen = pygame.Surface((WINDOW, WINDOW))
    env = MazeEnv()
    frame = env.reset()
    draw(screen, env, frame)
    assert np.array_equal(frame, render(env.grid, env.x, env.y, env.angle))
    shown = pygame.surfarray.array3d(screen).swapaxes(0, 1)
    differs = (shown != frame.repeat(8, axis=0).repeat(8, axis=1)).any(axis=2)
    rows, cols = np.nonzero(differs)
    assert differs.any()
    assert MINIMAP.collidepoint(cols.min(), rows.min()) and MINIMAP.collidepoint(cols.max(), rows.max())


def test_game_runs_at_20_steps_per_second_and_a_held_key_turns_once_per_step(monkeypatch):
    calls = []

    def spy(screen, env, frame):
        calls.append((time.perf_counter(), env.steps, env.turns))
        if len(calls) == 1:  # press D once and never release it
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        if len(calls) == 32:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(play_real, "draw", spy)
    play_real.main()
    (t0, s0, turns0), (t1, s1, turns1) = calls[1], calls[31]
    assert s1 - s0 == 30 and turns1 - turns0 == 30
    print(f"{(s1 - s0) / (t1 - t0):.2f} steps per second")
    assert (s1 - s0) / (t1 - t0) == pytest.approx(20, abs=1)
