import numpy as np
import pytest
import torch

from data.drift_set import record_long
from eval.metrics import evaluate, load_episodes, plot, table, typical_lost
from eval.views import VALID, ViewLibrary, right_place
from game.maze_env import MazeEnv


@pytest.fixture(scope="module")
def episodes(tmp_path_factory):
    path = tmp_path_factory.mktemp("drift") / "d.h5"
    record_long(path, episodes=3, length=45, seed=0)
    return load_episodes(path, length=44)


class RealGame:
    """A perfect "model": it plays the real game from the true pose after the 4 seed frames."""

    def __init__(self, states):
        self.envs = [MazeEnv() for _ in states]
        for env, pose in zip(self.envs, states[:, 3]):
            env.reset(tuple(map(float, pose)))

    def predict(self, context, action):
        frames = np.stack([env.step(int(a))[0] for env, a in zip(self.envs, action)])
        return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1


def score(model, episodes):
    library = ViewLibrary(points=[(1.5, 2.5)], device="cpu", workers=1)
    difference = lambda a, b: (a - b).abs().mean((1, 2, 3))
    return evaluate(model, *episodes, library, difference, device="cpu")


def test_the_real_game_gets_a_perfect_score_so_actions_and_frames_line_up(episodes):
    result = score(RealGame(episodes[2]), episodes)
    assert result["psnr"].shape == result["lpips"].shape == (3, 40)
    assert result["view"].shape == (3, 4, 3)  # frames 10, 20, 30, 40
    # float32 poses after 4 frames can move an edge by one pixel, hence not exactly the cap of 60
    assert result["psnr"].mean() > 45 and result["lpips"].max() < 0.02


def test_standing_still_scores_worse_the_longer_it_goes_on(episodes):
    class Frozen:
        def predict(self, context, action):
            return context[:, 9:12]

    result = score(Frozen(), episodes)
    assert result["psnr"].mean() < 30 and result["lpips"][:, 20:].mean() > result["lpips"][:, :2].mean()


def test_first_lost_and_the_scored_frames_use_the_right_frame_numbers(episodes):
    """The library is replaced by one that reads "cells off" from the first column of the states."""
    class Library:
        def match(self, frames, states):
            return np.stack([np.zeros(len(states)), states[:, 0], np.zeros(len(states))], 1)

    frames, actions, states = episodes
    states = np.zeros_like(states)
    states[0, 4 + 17 :, 0] = 9                       # wrong from the 18th made frame on
    states[1, 4 + 9, 0] = states[1, 4 + 39, 0] = 9   # wrong only at frames 10 and 40: never lost
    result = evaluate(RealGame(episodes[2]), frames, actions, states, Library(), lambda a, b: (a - b).mean((1, 2, 3)), "cpu")
    assert result["lost"].tolist() == [17, -1, -1]
    assert result["view"][:, :, 1].tolist() == [[0, 9, 9, 9], [9, 0, 0, 9], [0, 0, 0, 0]]
    assert typical_lost(result["lost"]) == np.inf and typical_lost(np.array([17, 20, -1])) == 21


def test_the_table_and_the_plot_take_all_six_models(tmp_path):
    rng = np.random.default_rng(0)
    one = lambda: {"psnr": rng.random((3, 500)), "lpips": rng.random((3, 500)), "view": rng.random((3, 50, 3)),
                   "lost": np.array([4, 9, -1])}
    results = {name: one() for name in ("real", "a", "b", "c", "d", "e", "f")}
    text = table(results)
    assert len({line.count("|") for line in text.splitlines()}) == 1 and text.splitlines()[-1].endswith("| 10 | - | - | - | - | - |")
    plot(results, tmp_path / "p.png", "six")
    assert (tmp_path / "p.png").stat().st_size > 10_000


def test_first_lost_difference_is_between_the_medians():
    from eval.metrics import lost_difference
    early, late = np.arange(20, 40), np.arange(30, 50)
    middle, low, high = lost_difference(late, early)
    assert middle == 10 and 0 < low <= 10 <= high
    assert lost_difference(early, early) == (0, 0, 0)
    assert lost_difference(np.array([5, 7, -1]), np.array([5, 7, 9]))[0] == 0  # one never lost: the median still exists
