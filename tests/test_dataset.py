import json

import h5py
import numpy as np
import pytest
import torch

from model.dataset import FrameDataset


def to_bytes(t):
    return ((t + 1) * 127.5).round().to(torch.uint8).numpy()


def test_a_sample_is_4_past_frames_the_action_and_the_next_frame(tiny):
    data = FrameDataset(tiny[0], "train", tiny[1])
    with h5py.File(tiny[0]) as f:
        frames, actions = f["frames"][:], f["actions"][:]
    for k in (0, 7, len(data) - 1):
        context, action, target = data[k]
        i = data.index[k]
        assert context.shape == (12, 64, 64) and target.shape == (3, 64, 64)
        assert context.dtype == torch.float32 and context.min() >= -1 and context.max() <= 1
        for t in range(4):  # oldest first
            assert np.array_equal(to_bytes(context[3 * t : 3 * t + 3]).transpose(1, 2, 0), frames[i - 3 + t])
        assert np.array_equal(to_bytes(target).transpose(1, 2, 0), frames[i + 1])
        assert action == actions[i]


def test_samples_never_mix_episodes_and_no_valid_sample_is_missing(tiny):
    with h5py.File(tiny[0]) as f:
        starts = f["episode_starts"][:]
        episode_of = np.searchsorted(starts, np.arange(len(f["frames"])), side="right") - 1
        lengths = np.diff(np.append(starts, len(f["frames"])))
    splits = json.loads(tiny[1].read_text())
    for name, ids in splits.items():
        data = FrameDataset(tiny[0], name, tiny[1])
        assert (episode_of[data.index - 3] == episode_of[data.index + 1]).all()
        assert set(episode_of[data.index]) <= set(ids)
        assert len(data) == sum(max(0, n - 4) for n in lengths[ids])
        assert (data.actions[data.index] >= 0).all()


def test_batch_gives_the_same_as_single_samples(tiny):
    data = FrameDataset(tiny[0], "train", tiny[1])
    context, action, target = data.batch(np.array([5, 0, 9]))
    for row, k in enumerate((5, 0, 9)):
        c, a, t = data[k]
        assert torch.equal(context[row], c) and action[row] == a and torch.equal(target[row], t)


def test_limit_keeps_the_first_samples(tiny):
    assert np.array_equal(FrameDataset(tiny[0], "train", tiny[1], limit=100).index,
                          FrameDataset(tiny[0], "train", tiny[1]).index[:100])


def test_splits_from_another_recording_are_rejected(tiny, tmp_path):
    (tmp_path / "wrong.json").write_text(json.dumps({"train": [0, 1], "val": [2], "test": [3]}))
    with pytest.raises(ValueError):
        FrameDataset(tiny[0], "train", tmp_path / "wrong.json")
