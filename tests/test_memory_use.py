import numpy as np

from eval.memory_use import NEW, OLD, other_past
from model.dataset import CONTEXT


def test_only_the_asked_part_of_the_past_is_swapped_and_with_another_episode():
    episodes, length = 3, 90
    frames = np.zeros((episodes, length, 64, 64, 3), dtype=np.uint8)
    frames += (np.arange(episodes)[:, None] * 100 + np.arange(length)).astype(np.uint8)[:, :, None, None, None]
    actions = np.arange(episodes)[:, None] * 1000 + np.arange(length)
    e, t = np.array([0, 2]), np.array([61, 70])  # frame t + 3 is the newest one
    pixel = lambda f: f[:, :, 0, 0, 0].astype(int)

    f, k = other_past(frames, actions, e, t, 2)
    assert f.shape[1] == 65 and k.shape[1] == 64 + 2
    assert pixel(f)[0].tolist() == list(range(0, 65)) and k[1].tolist() == list(range(2009, 2075))

    f2, k2 = other_past(frames, actions, e, t, 2, frames_from=OLD)
    assert np.array_equal(k2, k) and np.array_equal(f2[:, -CONTEXT:], f[:, -CONTEXT:])  # the 4 newest stay
    assert (pixel(f2)[:, :-CONTEXT] != pixel(f)[:, :-CONTEXT]).all()

    f3, k3 = other_past(frames, actions, e, t, 2, keys_from=OLD)
    assert np.array_equal(f3, f) and np.array_equal(k3[:, 61:], k[:, 61:])  # the 3 keys between them stay too
    assert (k3[:, :61] // 1000 != k[:, :61] // 1000).all()

    f4, _ = other_past(frames, actions, e, t, 2, frames_from=NEW)
    assert np.array_equal(f4[:, :-CONTEXT], f[:, :-CONTEXT]) and (pixel(f4)[:, -CONTEXT:] != pixel(f)[:, -CONTEXT:]).all()
