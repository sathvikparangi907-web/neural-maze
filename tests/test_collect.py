import h5py
import numpy as np
import pytest

from data.collect import MIX, collect, record
from data.merge import merge
from game.maps import FLOOR, MAZE
from game.maze_env import MazeEnv


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "a.h5"
    record(path, frames=6000, seed=0, episode_steps=700)
    return path


def episodes(f):
    starts = list(f["episode_starts"]) + [len(f["frames"])]
    return list(zip(starts[:-1], starts[1:]))


def test_format_matches_claude_md(recording):
    with h5py.File(recording) as f:
        n, e = 6000, len(f["episode_starts"])
        assert f["frames"].shape == (n, 64, 64, 3) and f["frames"].dtype == np.uint8
        assert f["frames"].chunks[0] == 256 and f["frames"].compression == "lzf"
        assert f["actions"].shape == (n,) and f["actions"].dtype == np.int8
        assert f["state"].shape == (n, 3) and f["state"].dtype == np.float32
        assert e > 1 and f["episode_starts"][0] == 0


def test_only_the_last_frame_of_each_episode_has_action_minus_1(recording):
    with h5py.File(recording) as f:
        last = [end - 1 for _, end in episodes(f)]
        assert np.flatnonzero(f["actions"][:] == -1).tolist() == last


def test_replaying_the_saved_actions_gives_exactly_the_same_frames(recording):
    """Proves actions[i] is the action that leads from frame i to frame i + 1."""
    env = MazeEnv()
    with h5py.File(recording) as f:
        for start, end in episodes(f):
            frames, actions = f["frames"][start:end], f["actions"][start:end]
            assert np.array_equal(env.reset(tuple(map(float, f["state"][start]))), frames[0])
            for i in range(end - start - 1):
                frame, _ = env.step(int(actions[i]))
                assert np.array_equal(frame, frames[i + 1]), (start, i)


def test_replay_would_notice_actions_shifted_by_one(recording):
    env = MazeEnv()
    with h5py.File(recording) as f:
        start, end = episodes(f)[0]
        env.reset(tuple(map(float, f["state"][start])))
        same = [np.array_equal(env.step(int(a))[0], frame)
                for a, frame in zip(f["actions"][start + 1:end - 1], f["frames"][start + 1:end])]
        assert not all(same)


def test_same_seed_same_data_and_other_seed_other_data(recording, tmp_path):
    record(tmp_path / "b.h5", frames=6000, seed=0, episode_steps=700)
    record(tmp_path / "c.h5", frames=6000, seed=1, episode_steps=700)
    with h5py.File(recording) as a, h5py.File(tmp_path / "b.h5") as b, h5py.File(tmp_path / "c.h5") as c:
        assert all(np.array_equal(a[k][:], b[k][:]) for k in a)
        assert not np.array_equal(a["actions"][:], c["actions"][:])


def test_merge_joins_files_and_shifts_episode_starts(recording, tmp_path):
    record(tmp_path / "b.h5", frames=700, seed=5, episode_steps=300)
    merge([recording, tmp_path / "b.h5"], tmp_path / "all.h5")
    with h5py.File(recording) as a, h5py.File(tmp_path / "b.h5") as b, h5py.File(tmp_path / "all.h5") as m:
        for key in ("frames", "actions", "state"):
            assert np.array_equal(m[key][:], np.concatenate([a[key][:], b[key][:]]))
        assert m["episode_starts"][:].tolist() == a["episode_starts"][:].tolist() + [
            6000 + s for s in b["episode_starts"][:]]


def test_workers_make_one_file_of_the_right_size_and_leave_no_parts(tmp_path):
    collect(tmp_path / "w.h5", frames=1001, seed=0, workers=2, episode_steps=300)
    assert [p.name for p in tmp_path.iterdir()] == ["w.h5"]
    with h5py.File(tmp_path / "w.h5") as f:
        assert len(f["frames"]) == len(f["actions"]) == len(f["state"]) == 1001
        assert not np.array_equal(f["state"][0], f["state"][501])  # workers use different seeds


def test_an_existing_recording_is_not_overwritten(tmp_path):
    (tmp_path / "x.h5").write_text("precious")
    with pytest.raises(FileExistsError):
        collect(tmp_path / "x.h5", frames=10, seed=0, workers=1)
    assert (tmp_path / "x.h5").read_text() == "precious"


def test_mix_adds_up_to_one():
    assert sum(MIX.values()) == pytest.approx(1)
