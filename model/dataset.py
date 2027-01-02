"""Training samples: past frames + action -> next frame, scaled to [-1, 1].

    python -m model.dataset     # save a picture of 5 samples

The frames are 6 GB uncompressed, too much for the laptop's memory, and reading random
frames from the compressed .h5 is slow. So they are unpacked once into a plain .npy file
next to it and memory-mapped: the system keeps in RAM whatever fits.
"""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from game.compass import add_compass

CONTEXT = 4             # real frames every model starts from
HISTORY = (3, 2, 1, 0)  # which past frames a model sees, in steps back from now
ACTIONS = ["none", "forward", "back", "left", "right"]


def open_frames(h5_path, cache_dir=None):
    """The frames as a memory-mapped array; unpacks the .h5 the first time."""
    h5_path = Path(h5_path)
    cache = Path(cache_dir or h5_path.parent) / f"{h5_path.stem}.frames.npy"
    if not cache.exists() or cache.stat().st_mtime < h5_path.stat().st_mtime:
        print(f"unpacking {h5_path} to {cache} (only once)", flush=True)
        partial = cache.with_suffix(".partial")
        with h5py.File(h5_path) as f:
            frames = f["frames"]
            out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=frames.shape)
            for i in range(0, len(frames), 4096):
                out[i : i + 4096] = frames[i : i + 4096]
            out.flush()
        partial.rename(cache)
    return np.load(cache, mmap_mode="r")


class FrameDataset(Dataset):
    def __init__(self, path, split, splits="data/splits.json", limit=None, cache_dir=None,
                 history=HISTORY, past_actions=0, compass=False):
        """compass: draw the strip of game/compass.py on every frame, from the recorded angles."""
        self.history, self.past_actions = np.array(history), past_actions
        with h5py.File(path) as f:
            starts, self.actions = f["episode_starts"][:], f["actions"][:]
            self.angles = f["state"][:, 2] if compass else None
        ends = np.append(starts[1:], len(self.actions))
        splits = json.loads(Path(splits).read_text())
        if sorted(sum(splits.values(), [])) != list(range(len(starts))):
            raise ValueError(f"the splits do not belong to {path}: run data.split again")
        self.frames = open_frames(path, cache_dir)
        # Sample i uses frames i-3 .. i+1, which must all lie inside one episode.
        # Before the start of the episode its first frame is repeated, with action "none".
        self.index = np.concatenate([np.arange(starts[e] + CONTEXT - 1, ends[e] - 1) for e in splits[split]])[:limit]
        self.start = starts[np.searchsorted(starts, self.index, side="right") - 1]

    def __len__(self):
        return len(self.index)

    def look(self, i):
        return self.frames[i] if self.angles is None else add_compass(self.frames[i], self.angles[i])

    def read(self, ks, own=0):
        """The slow part of batch(): fetch bytes from disk. Safe to run in another thread.

        own: for train.own_pictures. Then every frame and action from `own` steps further back is
        returned, and how many steps the newest frame is from the start of its episode.
        """
        i, start = self.index[ks][:, None], self.start[ks][:, None]
        if own:
            t, j = i + np.arange(-max(self.history) - own, 2), i + np.arange(-self.past_actions - own, 1)
            actions = np.where(j >= start, self.actions[np.maximum(j, 0)], 0).astype(np.int64)
            return self.look(np.maximum(t, start)), actions, (i - start)[:, 0]
        frames = self.look(np.maximum(i - np.append(self.history, -1), start))
        if not self.past_actions:
            return frames, self.actions[i[:, 0]].astype(np.int64)
        j = i + np.arange(-self.past_actions, 1)
        return frames, np.where(j >= start, self.actions[np.maximum(j, 0)], 0).astype(np.int64)

    def batch(self, ks, device="cpu"):
        """context (B, 12, 64, 64) oldest frame first, action (B,), target (B, 3, 64, 64).

        With past actions, action is (B, past + 1), and its last column is the action to do now.
        """
        return self.to_tensors(*self.read(ks), device)

    @staticmethod
    def to_tensors(frames, action, device):
        frames = torch.from_numpy(frames).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        return frames[:, :-1].flatten(1, 2), torch.from_numpy(action).to(device), frames[:, -1]

    def __getitem__(self, k):
        context, action, target = self.batch(np.array([k]))
        return context[0], action[0], target[0]


def save_samples_picture(data, path, seed=0):
    """One random sample per action: 4 past frames, the action and the next frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(5, 5, figsize=(11, 11.5), layout="constrained")
    for a, row in enumerate(axes):
        k = rng.choice(np.flatnonzero(data.actions[data.index] == a))
        context, _, target = data[k]
        for ax, frame, title in zip(row, [*context.view(4, 3, 64, 64), target],
                                    ["3 steps ago", "2 steps ago", "1 step ago", "now", f"after {ACTIONS[a].upper()}"]):
            ax.imshow((frame.permute(1, 2, 0) + 1) / 2)
            ax.set_title(title, weight="bold" if "after" in title else "normal")
            ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    print("saved", path)


if __name__ == "__main__":
    data = FrameDataset("data/maze_500k.h5", "train")
    print(f"{len(data):,} training samples")
    save_samples_picture(data, Path("outputs/model/samples.png"))
