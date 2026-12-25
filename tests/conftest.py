import json

import pytest

from data.collect import record
from data.split import make_splits


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A small recording with splits: (h5 path, splits path)."""
    import h5py
    folder = tmp_path_factory.mktemp("tiny")
    record(folder / "tiny.h5", frames=2500, seed=0, episode_steps=80)
    with h5py.File(folder / "tiny.h5") as f:
        splits = make_splits(len(f["episode_starts"]))
    (folder / "splits.json").write_text(json.dumps(splits))
    return folder / "tiny.h5", folder / "splits.json"
