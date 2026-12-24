import numpy as np
from PIL import Image

from data.collect import collect
from data.inspect_data import coverage, inspect
from game.maps import FLOOR, MAZE


def test_coverage_counts_cells_and_actions_in_percent():
    state = np.array([[1.5, 2.5, 0], [1.2, 2.9, 0], [4.5, 1.5, 0], [4.5, 1.5, 0]])
    cells, actions = coverage(state, np.array([1, 1, 3, -1]))
    assert cells[2, 1] == 50 and cells[1, 4] == 50 and cells.sum() == 100
    assert actions.tolist() == [0, 200 / 3, 0, 100 / 3, 0]  # -1 is not an action


def test_inspect_saves_the_report_and_10_moving_gifs(tmp_path):
    collect(tmp_path / "a.h5", frames=1500, seed=0, workers=1, episode_steps=400)
    inspect(tmp_path / "a.h5", tmp_path / "out")
    assert (tmp_path / "out/coverage.png").stat().st_size > 10_000
    gifs = sorted((tmp_path / "out").glob("clip_*.gif"))
    assert len(gifs) == 10
    for gif in gifs:
        with Image.open(gif) as im:
            assert im.n_frames > 1 and im.info["duration"] == 50  # 20 frames per second
