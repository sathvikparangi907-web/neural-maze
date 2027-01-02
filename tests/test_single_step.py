import numpy as np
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


def test_sample_losses_are_one_per_sample_and_use_the_same_noise_for_every_model():
    from eval.single_step import sample_losses

    class Data:
        def batch(self, ks, device):
            return None, None, torch.tensor(ks, dtype=torch.float32)

    class Model:
        def loss(self, context, action, target):
            return (target + torch.rand(1)).mean()

    a, b = (sample_losses(Model(), Data(), np.array([3, 5, 9]), "cpu") for _ in range(2))
    assert a.shape == (3,) and (a == b).all() and (np.floor(a) == [3, 5, 9]).all()
