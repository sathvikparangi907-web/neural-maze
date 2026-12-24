"""Join several recordings into one: python -m data.merge a.h5 b.h5 --out all.h5"""
import argparse
from pathlib import Path

import h5py
import numpy as np

CHUNK = 256


def create(f):
    """The empty datasets of a recording (format in CLAUDE.md)."""
    f.create_dataset("frames", (0, 64, 64, 3), np.uint8, maxshape=(None, 64, 64, 3),
                     chunks=(CHUNK, 64, 64, 3), compression="lzf")
    f.create_dataset("actions", (0,), np.int8, maxshape=(None,), chunks=(CHUNK * 16,))
    f.create_dataset("state", (0, 3), np.float32, maxshape=(None, 3), chunks=(CHUNK * 16, 3))
    f.create_dataset("episode_starts", (0,), np.int64, maxshape=(None,), chunks=(1024,))


def append(dataset, values):
    old = len(dataset)
    dataset.resize(old + len(values), axis=0)
    dataset[old:] = values


def merge(paths, out):
    with h5py.File(out, "w-") as target:  # "w-" refuses to overwrite an existing file
        create(target)
        for path in paths:
            with h5py.File(path) as f:
                append(target["episode_starts"], f["episode_starts"][:] + len(target["frames"]))
                for key in ("frames", "actions", "state"):
                    for i in range(0, len(f[key]), CHUNK * 16):  # in pieces, to save memory
                        append(target[key], f[key][i : i + CHUNK * 16])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    merge(args.parts, args.out)
    print("saved", args.out)
