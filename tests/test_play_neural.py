import os

os.environ["SDL_VIDEODRIVER"] = "dummy"  # no window needed

import numpy as np
import pygame
import pytest
import torch

import play_neural
from game.maps import COLOURS, EXIT
from game.maze_env import FORWARD, LEFT, NONE, RIGHT, MazeEnv
from model.dataset import HISTORY
from play_neural import AIGame, RealGame, looks_like_exit, random_start


class Spy:
    """A "model" that remembers its inputs and answers with a flat picture: 10, 20, 30, ..."""
    history, past_actions = HISTORY, 0

    def __init__(self):
        self.seen = []

    def predict(self, context, action):
        self.seen.append((context, action))
        return torch.full((1, 3, 64, 64), 10 * len(self.seen) / 127.5 - 1)


class LongSpy(Spy):
    history, past_actions = (64, 32, 16, 8, 3, 2, 1, 0), 64


def values(context):
    return ((context[0, ::3, 0, 0] + 1) * 127.5).round().int().tolist()


def flat(*numbers):
    return [np.full((64, 64, 3), n, dtype=np.uint8) for n in numbers]


def test_after_the_real_start_the_ai_only_sees_its_own_pictures_and_the_keys():
    model = Spy()
    ai = AIGame(model, "cpu")
    ai.start(flat(201, 202, 203, 204), [NONE] * 3)
    for key in (FORWARD, LEFT, RIGHT, NONE, FORWARD):
        ai.step(key)
    assert [values(c) for c, _ in model.seen] == [[201, 202, 203, 204], [202, 203, 204, 10], [203, 204, 10, 20],
                                                  [204, 10, 20, 30], [10, 20, 30, 40]]
    assert [a.item() for _, a in model.seen] == [FORWARD, LEFT, RIGHT, NONE, FORWARD]
    assert (ai.frame == 50).all() and ai.frame.shape == (64, 64, 3) and ai.frame.dtype == np.uint8


def test_a_model_with_longer_memory_gets_the_real_past_and_keys():
    model = LongSpy()
    ai = AIGame(model, "cpu")
    ai.start(flat(*range(100, 165)), [1 + i % 4 for i in range(64)])
    ai.step(RIGHT)
    context, action = model.seen[0]
    assert values(context) == [100, 132, 148, 156, 161, 162, 163, 164]
    assert action[0].tolist() == [1 + i % 4 for i in range(64)] + [RIGHT]


def test_the_real_game_keeps_its_last_frames_and_the_keys_between_them():
    game, env = RealGame(), MazeEnv()
    want = [env.reset()] + [env.step(NONE)[0] for _ in range(3)]
    assert len(game.keys) == 3 and all(np.array_equal(a, b) for a, b in zip(game.frames, want, strict=True))
    keys = [RIGHT, FORWARD] * 40
    want += [env.step(k)[0] for k in keys]
    for k in keys:
        game.step(k)
    assert len(game.frames) == 65 and list(game.keys) == keys[-64:]
    assert all(np.array_equal(a, b) for a, b in zip(game.frames, want[-65:], strict=True))


def test_only_an_almost_fully_pink_picture_is_the_exit():
    pink = np.full((64, 64, 3), COLOURS[EXIT], dtype=np.uint8)
    assert looks_like_exit(pink) and looks_like_exit(pink - 6)
    half = pink.copy()
    half[:32] = 60
    assert not looks_like_exit(half) and not looks_like_exit(MazeEnv().reset())


def test_the_ai_picture_stays_at_the_exit_until_a_new_start():
    class Pink(Spy):
        def predict(self, context, action):
            super().predict(context, action)
            return (torch.tensor(COLOURS[EXIT]) / 127.5 - 1).view(1, 3, 1, 1).expand(1, 3, 64, 64)

    ai = AIGame(Pink(), "cpu")
    ai.start(flat(1, 2, 3, 4), [NONE] * 3)
    ai.step(FORWARD)
    ai.step(FORWARD)
    assert ai.at_exit and len(ai.model.seen) == 1
    ai.start(flat(1, 2, 3, 4), [NONE] * 3)
    assert not ai.at_exit


def test_a_random_start_is_four_real_frames_of_someone_standing_still():
    frames, keys = random_start(np.random.default_rng(0))
    assert len(frames) == 4 and keys == [NONE] * 3 and all(np.array_equal(f, frames[0]) for f in frames)
    assert not np.array_equal(random_start(np.random.default_rng(1))[0][0], frames[0])


@pytest.mark.parametrize("ai_only", [False, True])
def test_playing_with_keys(monkeypatch, ai_only):
    """Hold D, tap T, tap R: both games get the same keys, and T and R give the AI real frames again."""
    model, shown, starts, real_steps = Spy(), [], [], []
    start, step = AIGame.start, RealGame.step
    monkeypatch.setattr(AIGame, "start", lambda self, f, k: (starts.append((list(f), list(k))), start(self, f, k))[1])
    monkeypatch.setattr(RealGame, "step", lambda self, a: (real_steps.append(a), step(self, a))[1])
    press = {3: pygame.K_d, 10: pygame.K_t, 14: pygame.K_r}

    def spy(screen, *args):
        shown.append(args)
        if len(shown) in press:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=press[len(shown)]))
        if len(shown) == 20:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(play_neural, "draw", spy)
    play_neural.play(model, "spy", ai_only=ai_only, device="cpu")
    keys = [a.item() for _, a in model.seen][-20:]
    assert keys.count(RIGHT) >= 14 and keys[0] == NONE
    assert len(starts) == 3  # at the beginning, T and R
    if ai_only:
        assert not real_steps  # no game code runs while playing
    else:
        assert len(starts[1][0]) > 4  # the real game's own last frames
        assert np.array_equal(starts[2][0][0], MazeEnv().reset())


def test_the_window_shows_both_pictures_and_the_messages():
    pygame.init()
    game, ai = RealGame(), AIGame(Spy(), "cpu")
    ai.start(game.frames, game.keys)
    for only, width in ((False, 2 * 512 + play_neural.GAP), (True, 512)):
        screen = pygame.Surface(play_neural.window_size(only))
        assert screen.get_width() == width
        play_neural.draw(screen, None if only else game, ai, "spy", 20.0, 5.0)
        picture = pygame.surfarray.array3d(screen).swapaxes(0, 1)[:512, -512:]
        assert np.array_equal(picture, ai.frame.repeat(8, axis=0).repeat(8, axis=1))
        ai.at_exit = True
        play_neural.draw(screen, None if only else game, ai, "spy", 20.0, 5.0)
        assert not np.array_equal(pygame.surfarray.array3d(screen).swapaxes(0, 1)[:512, -512:], picture)
        ai.at_exit = False
