import h5py
import numpy as np
import pytest

from data.drift_set import record_long
from data.verify import verify


def test_every_episode_is_exactly_as_long_as_asked_and_replays(tmp_path):
    record_long(tmp_path / "d.h5", episodes=4, length=120, seed=3)
    with h5py.File(tmp_path / "d.h5") as f:
        assert f["episode_starts"][:].tolist() == [0, 120, 240, 360]
        assert len(f["frames"]) == len(f["actions"]) == len(f["state"]) == 480
        assert np.flatnonzero(f["actions"][:] == -1).tolist() == [119, 239, 359, 479]
    result = verify(tmp_path / "d.h5", workers=2)
    assert result["bad_episodes"] == [] and result["duplicates"] == 0


def test_an_existing_file_is_not_overwritten(tmp_path):
    (tmp_path / "d.h5").write_text("precious")
    with pytest.raises(FileExistsError):
        record_long(tmp_path / "d.h5", episodes=1, length=10, seed=0)
