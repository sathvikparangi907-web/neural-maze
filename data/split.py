"""Split a recording by episode: python -m data.split data/maze_500k.h5

Writes data/splits.json with the episode numbers for train (90%), val (5%) and test (5%).
Whole episodes, because neighbouring frames are almost identical: splitting by frame
would put near copies of the training frames into the test set.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def make_splits(episodes, seed=0):
    order = np.random.default_rng(seed).permutation(episodes).tolist()
    held_out = round(0.05 * episodes)
    return {"train": sorted(order[2 * held_out:]), "val": sorted(order[:held_out]),
            "test": sorted(order[held_out : 2 * held_out])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/splits.json"))
    args = ap.parse_args()
    with h5py.File(args.path) as f:
        starts, frames = f["episode_starts"][:], len(f["frames"])
    splits = make_splits(len(starts))
    args.out.write_text(json.dumps(splits))
    lengths = np.diff(np.append(starts, frames))
    for name, ids in splits.items():
        print(f"{name:6s}{len(ids):5d} episodes {lengths[ids].sum():7d} frames, "
              f"{(lengths[ids] > 500).sum()} longer than 500 frames")
    print("saved", args.out)
