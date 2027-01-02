"""Does a generated frame look like a real view of the maze, and is it the right place?

The library holds real views from everywhere the player can stand: a grid of positions
0.1 cells apart, 120 directions each. A frame is compared with all of them. Only the maze part
counts: the top rows, where some models have a compass strip, are left out for every model.
"""
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from game.compass import ROWS
from game.maps import MAZE
from game.maze_env import MazeEnv, render_fast

SPACING, DIRECTIONS = 0.1, 120
NEAR_CELLS, NEAR_DEGREES = 0.5, 15.0  # "the right place" means within both of these
# Set on real validation frames (python -m eval.views):
TIE = 0.001    # views this close to the best match count as looking the same
VALID = 0.008  # 99% of real frames have a library view at least this close


def standing_points():
    """All grid positions (x, y) where the player fits, the exit included."""
    env, line = MazeEnv(), np.arange(1 + SPACING / 2, MAZE.shape[0] - 1, SPACING)
    return [(x, y) for y in line for x in line if not env._hits_wall(x, y)]


def half(frames):
    """uint8 frames (N, 64, 64, 3) -> (N, 3, 32, 32) uint8: half size is plenty to tell views apart."""
    x = torch.as_tensor(frames).permute(0, 3, 1, 2).float()
    return F.avg_pool2d(x, 2).round().byte()


def small(frames):
    """Half size, and only the maze part: (N, 2880)"""
    return half(frames)[:, :, ROWS // 2 :].flatten(1)


def _views_from(point):
    torch.set_num_threads(1)  # each worker already has its own core
    angles = np.arange(DIRECTIONS) * 2 * math.pi / DIRECTIONS
    return half(np.stack([render_fast(MAZE, *point, a) for a in angles])).flatten(1).numpy()


class ViewLibrary:
    def __init__(self, points=None, cache=None, device="cuda", workers=6):
        points, self.device = points or standing_points(), device
        if cache and Path(cache).exists():
            self.views = np.load(cache, mmap_mode="r")
        else:
            with get_context("spawn").Pool(workers) as pool:  # fork and torch do not mix
                self.views = np.concatenate(pool.map(_views_from, points, chunksize=16))
            if cache:
                np.save(cache, self.views)
        assert len(self.views) == len(points) * DIRECTIONS, f"delete {cache}: it is from another library"
        self.views = self.views.reshape(-1, 3, 32, 32)[:, :, ROWS // 2 :].reshape(len(self.views), -1)
        angles = np.arange(DIRECTIONS) * 360 / DIRECTIONS
        self.xy = torch.tensor(points, dtype=torch.float32, device=device).repeat_interleave(DIRECTIONS, 0)
        self.degrees = torch.tensor(angles, dtype=torch.float32, device=device).repeat(len(points))

    def distances(self, frames, block=20_000):
        """Yields (slice of the library, mean squared difference to every frame), pixels on [-1, 1]."""
        scale = lambda x: x.to(self.device).float() / 127.5 - 1
        q = scale(small(frames))
        for i in range(0, len(self.views), block):
            v = scale(torch.as_tensor(self.views[i : i + block]))
            d = ((q ** 2).sum(1)[:, None] + (v ** 2).sum(1) - 2 * q @ v.T) / q.shape[1]
            yield slice(i, i + len(v)), d.clamp(min=0)

    @torch.no_grad()
    def match(self, frames, states, tie=TIE):
        """For each frame: distance to the closest view, and how far that view is from the truth.

        Many places look alike. Every view within `tie` of the closest one counts as an equally
        good match, and the one nearest to the true pose is used: a frame is never blamed for
        a view that nobody could tell apart. Returns (distance, cells off, degrees off).
        """
        states = torch.as_tensor(states, device=self.device).float()
        best = torch.full((len(frames),), math.inf, device=self.device)
        for _, d in self.distances(frames):
            best = torch.minimum(best, d.min(1).values)
        off, cells, degrees = (torch.full_like(best, math.inf) for _ in range(3))
        for part, d in self.distances(frames):
            c = torch.hypot(states[:, :1] - self.xy[part, 0], states[:, 1:2] - self.xy[part, 1])  # cdist is 10x slower
            a = ((self.degrees[part] - torch.rad2deg(states[:, 2:]) + 180) % 360 - 180).abs()
            o = torch.maximum(c / NEAR_CELLS, a / NEAR_DEGREES).masked_fill(d > best[:, None] + tie, math.inf)
            o, pick = o.min(1)
            better = o < off
            off = torch.where(better, o, off)
            cells = torch.where(better, c.gather(1, pick[:, None])[:, 0], cells)
            degrees = torch.where(better, a.gather(1, pick[:, None])[:, 0], degrees)
        return torch.stack([best, cells, degrees], 1).cpu().numpy()


def right_place(cells, degrees):
    return (cells <= NEAR_CELLS) & (degrees <= NEAR_DEGREES)


if __name__ == "__main__":  # check both scores on frames where the answer is known
    import h5py

    from model.dataset import FrameDataset

    library, data = ViewLibrary(cache="data/view_library.npy"), FrameDataset("data/maze_500k.h5", "val")
    print(f"{len(library.views):,} views")
    i = np.sort(np.random.default_rng(0).choice(data.index, 1500, replace=False))
    real = data.frames[i]
    with h5py.File("data/maze_500k.h5") as f:
        state = f["state"][:][i]
    other = np.roll(real, 750, axis=0)
    blurred = F.avg_pool2d(torch.tensor(real).permute(0, 3, 1, 2).float(), 7, 1, 3, count_include_pad=False)
    wave = (np.arange(64) + 5 * np.sin(np.arange(64) / 6)[:, None]).round().astype(int) % 64  # (row, column)
    print(f"{'frames':32s}{'median distance':>16s}{'99%':>9s}{'valid view':>12s}{'right place':>13s}")
    for name, frames in {"real": real, "real, from elsewhere": other,
                         "two real frames blended": (real // 2 + other // 2),
                         "real, blurred (7 pixels)": blurred.permute(0, 2, 3, 1).byte().numpy(),
                         "real, with wavy walls": real[:, np.arange(64)[:, None], wave]}.items():
        d, cells, degrees = library.match(frames, state).T
        print(f"{name:32s}{np.median(d):16.5f}{np.quantile(d, 0.99):9.5f}{(d <= VALID).mean():12.1%}"
              f"{right_place(cells, degrees).mean():13.1%}", flush=True)
