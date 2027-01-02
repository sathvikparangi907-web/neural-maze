"""The compass strip: the same in the game and in training, and the AI never gets the real angle."""
import inspect
import math

import h5py
import numpy as np
import pytest
import torch
import yaml

from game.compass import POSITIONS, ROWS, add_compass, read_compass, strip
from game.maps import COLOURS, EXIT, MAZE
from game.maze_env import LEFT, RIGHT, TURNS_PER_CIRCLE, MazeEnv, render_fast
from model.dataset import CONTEXT, FrameDataset
from sample import rollout
from tests.test_memory import LONG


def test_every_single_turn_moves_the_strip_by_2_pixels():
    for start in np.random.default_rng(0).uniform(0, 2 * math.pi, 50):
        env = MazeEnv(compass=True)
        before = env.reset((1.5, 2.5, start))[:ROWS]
        for action in [RIGHT] * (TURNS_PER_CIRCLE + 3) + [LEFT] * 5:
            after = env.step(action)[0][:ROWS]
            a, b = (before, after) if action == RIGHT else (after, before)
            assert (a[:, 2:] == b[:, :-2]).all()
            change = np.abs(after.astype(int) - before).max(-1) > 100  # clearly visible, not a shade
            assert change.sum() >= 2 * ROWS
            before = after


def test_all_directions_look_different_and_the_middle_shows_where_you_look():
    strips = strip(np.arange(POSITIONS) * 2 * math.pi / POSITIONS)
    assert len(np.unique(strips.reshape(POSITIONS, -1), axis=0)) == POSITIONS
    middles = [tuple(strip(math.radians(a))[0, 32]) for a in (0, 90, 180, 270)]
    assert len(set(middles)) == 4 and not set(middles) & set(COLOURS.values())


def test_the_compass_can_be_read_back_and_survives_a_little_noise():
    angles = np.random.default_rng(0).uniform(0, 2 * math.pi, 200)
    frames = add_compass(np.zeros((200, 64, 64, 3), np.uint8), angles)
    frames = np.clip(frames + np.random.default_rng(1).normal(0, 20, frames.shape), 0, 255).astype(np.uint8)
    off = np.abs((read_compass(frames) - np.degrees(angles) + 180) % 360 - 180)
    assert off.max() <= 180 / POSITIONS + 1e-6


def test_only_the_top_rows_change_and_the_game_without_compass_stays_the_same():
    pose = (3.3, 2.2, 1.0)
    plain, with_it = MazeEnv().reset(pose), MazeEnv(compass=True).reset(pose)
    assert (plain == render_fast(MAZE, *pose)).all()
    assert (plain[ROWS:] == with_it[ROWS:]).all() and (with_it[:ROWS] == strip(1.0)).all()


def test_the_recordings_with_a_strip_are_exactly_what_the_game_would_show(tiny):
    data = FrameDataset(tiny[0], "train", tiny[1], history=LONG, past_actions=64, compass=True)
    plain = FrameDataset(tiny[0], "train", tiny[1], history=LONG, past_actions=64)
    ks = np.random.default_rng(0).choice(len(data), 200, replace=False)
    frames, keys = data.read(ks)
    with h5py.File(tiny[0]) as f:
        state, actions = f["state"][:].astype(float), f["actions"][:]
    for row, i, start in zip(frames, data.index[ks], data.start[ks]):
        env = MazeEnv(compass=True)
        seen = [env.reset(tuple(state[start]))] + [env.step(a)[0] for a in actions[start : i + 1]]
        for frame, back in zip(row, [*LONG, -1]):
            assert (frame[:ROWS] == seen[max(i - start - back, 0)][:ROWS]).all()
    normal, normal_keys = plain.read(ks)
    assert (frames[:, :, ROWS:] == normal[:, :, ROWS:]).all() and (keys == normal_keys).all()


class Copycat(torch.nn.Module):
    """Repeats the newest picture, and remembers everything it was shown."""
    history, past_actions, compass = (3, 2, 1, 0), 0, True

    def __init__(self):
        super().__init__()
        self.shown = []

    def predict(self, context, action):
        self.shown.append(context.clone())
        return context[:, -3:]


def test_scoring_gives_the_ai_the_strip_in_the_4_start_frames_only():
    from eval.metrics import start_frames
    frames = np.zeros((2, 10, 64, 64, 3), np.uint8)
    states = np.random.default_rng(0).uniform(1, 3, (2, 10, 3))
    given = start_frames(Copycat(), frames, states)
    assert given.shape[1] == CONTEXT and not frames.any()  # the recording itself is left alone
    assert (given[:, :, :ROWS] == strip(states[:, :CONTEXT, 2])).all()
    Copycat.compass = False
    try:
        assert not start_frames(Copycat(), frames, states).any()
    finally:
        Copycat.compass = True
    assert list(inspect.signature(rollout).parameters) == ["model", "context", "before", "actions"]  # no place for an angle


def test_in_the_live_game_the_ai_draws_the_strip_itself():
    from play_neural import AIGame, RealGame
    game, model = RealGame(compass=True), Copycat()
    ai = AIGame(model, "cpu")
    ai.start(game.frames, game.keys)
    first = ai.frame.copy()
    assert (first[:ROWS] == strip(game.env.angle)).all()
    for _ in range(10):
        game.step(RIGHT)
        ai.step(RIGHT)
    assert (ai.frame == first).all()  # the real compass has turned, but the AI's only if it draws that
    assert (game.frames[-1][:ROWS] != first[:ROWS]).any()


def test_scores_ignore_the_strip():
    from eval.views import small
    from play_neural import looks_like_exit
    frame = MazeEnv().reset((3.3, 2.2, 1.0))
    assert torch.equal(small(frame[None]), small(add_compass(frame[None], np.array([2.0]))))
    pink = np.full((64, 64, 3), COLOURS[EXIT], np.uint8)
    assert looks_like_exit(add_compass(pink[None], np.array([2.0]))[0])


def test_scripts_that_cannot_start_a_compass_model_say_so(monkeypatch):
    from eval import metrics
    monkeypatch.setattr(metrics, "load_model", lambda *a: Copycat())
    with pytest.raises(ValueError, match="compass"):
        metrics.load_for_play("x", 3)
    assert metrics.load_for_play("x", 3, compass=True).compass


def test_the_run_differs_from_the_comparison_run_only_in_the_strip():
    compass, normal = (yaml.safe_load(open(f"configs/{n}.yaml")) for n in ("compass", "normal_more"))
    assert compass.pop("compass") is True
    assert compass | {"name": 0} == normal | {"name": 0}


def test_the_ais_own_compass_is_scored_against_the_true_direction():
    from eval.metrics import evaluate, table
    from eval.views import ViewLibrary
    states = np.zeros((2, 44, 3)) + [1.5, 2.5, 0]
    states[1, CONTEXT + 20 :, 2] = math.radians(90)  # the second player turns, but the copycat's strip stays
    frames = np.stack([[render_fast(MAZE, *s) for s in row] for row in states])
    library = ViewLibrary(points=[(1.5, 2.5)], device="cpu", workers=1)
    result = evaluate(Copycat(), frames, np.zeros((2, 44), int), states, library, lambda a, b: (a - b).mean((1, 2, 3)), "cpu")
    assert (result["compass"][0] < 0.01).all() and (result["compass"][1, :20] < 0.01).all()
    assert np.allclose(result["compass"][1, 20:], 90)
    assert (result["psnr"][0] == 60).all()  # the strip itself costs nothing
    long = {k: np.repeat(v, 20, 1)[:, :500] if k in ("compass", "psnr", "lpips") else v for k, v in result.items()}
    assert "compass right" in table({"a": long | {"view": np.zeros((2, 50, 3))}})
