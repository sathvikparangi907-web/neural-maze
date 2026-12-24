"""Prove a recording is correct: python -m data.verify data/small.h5

Replays every episode from its saved start with its saved actions and requires every
frame to be identical. Also looks for duplicated episodes and counts exits reached.
"""
import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

from game.maps import EXIT, MAZE
from game.maze_env import MazeEnv


def _replay(job):
    """Returns the numbers of the episodes that do not replay exactly."""
    path, episodes = job
    env, bad = MazeEnv(), []
    with h5py.File(path) as f:
        for number, start, end in episodes:
            frames, actions = f["frames"][start:end], f["actions"][start:end]
            same = np.array_equal(env.reset(tuple(map(float, f["state"][start]))), frames[0])
            for action, frame in zip(actions[:-1], frames[1:]):
                same = same and np.array_equal(env.step(int(action))[0], frame)
            if not same or actions[-1] != -1:
                bad.append(number)
    return bad


def verify(path, workers=8):
    with h5py.File(path) as f:
        starts = f["episode_starts"][:].tolist()
        state, actions = f["state"][:], f["actions"][:]
    spans = list(zip(range(len(starts)), starts, starts[1:] + [len(state)]))
    with Pool(workers) as pool:
        bad = pool.map(_replay, [(path, spans[w::workers]) for w in range(workers)])
    # Same start and same actions means the same episode.
    copies = Counter(state[a].tobytes() + actions[a:b].tobytes() for _, a, b in spans)
    last = np.array([b - 1 for _, _, b in spans])
    at_exit = MAZE[state[last, 1].astype(int), state[last, 0].astype(int)] == EXIT
    return {"episodes": len(spans), "replayed_steps": len(state) - len(spans),
            "bad_episodes": sorted(sum(bad, [])), "duplicates": len(spans) - len(copies),
            "reached_exit": int(at_exit.sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    result = verify(ap.parse_args().path)
    for key, value in result.items():
        print(f"{key:15s} {value}")
    if result["bad_episodes"] or result["duplicates"]:
        sys.exit("FAILED")
    print("OK: every frame replays exactly and no episode is duplicated")
