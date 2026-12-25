import torch

from eval.single_step import compare_with_copying
from model.dataset import FrameDataset


def test_copying_scores_the_same_as_copying_and_none_never_changes_the_frame(tiny):
    class Copy:
        def predict(self, context, action):
            return context[:, 9:12]

    data = FrameDataset(tiny[0], "train", tiny[1])
    table = compare_with_copying(Copy(), data, "cpu", batch=64)
    assert sum(row["samples"] for row in table.values()) == len(data)
    assert all(row["model"] == row["copy"] for row in table.values())
    assert table["none"]["copy"] == 0 and table["left"]["copy"] > 0
