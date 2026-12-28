import numpy as np
import pytest
import torch

from data.drift_set import record_long
from eval.metrics import evaluate, load_episodes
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
