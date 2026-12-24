import h5py
import numpy as np
import pytest

from data.collect import record
from data.merge import merge
from data.verify import verify


@pytest.fixture()
def recording(tmp_path):
    path = tmp_path / "a.h5"
    record(path, frames=3000, seed=0, episode_steps=300)
    return path


def test_a_good_recording_passes(recording):
    result = verify(recording, workers=2)
    assert result["replayed_steps"] == 3000 - result["episodes"]
    assert result["bad_episodes"] == [] and result["duplicates"] == 0
    assert 0 < result["reached_exit"] < result["episodes"]


def test_a_changed_pixel_is_found(recording):
    with h5py.File(recording, "r+") as f:
        frame = f["frames"][1]
        frame[5, 5, 0] ^= 1
        f["frames"][1] = frame
    assert verify(recording, workers=2)["bad_episodes"] == [0]


def test_a_wrong_action_is_found(recording):
    with h5py.File(recording, "r+") as f:
        f["actions"][0] = 3 if f["actions"][0] != 3 else 4
    assert verify(recording, workers=2)["bad_episodes"] == [0]


def test_duplicated_episodes_are_found(recording, tmp_path):
    merge([recording, recording], tmp_path / "twice.h5")
    result = verify(tmp_path / "twice.h5", workers=2)
    assert result["duplicates"] == result["episodes"] // 2
