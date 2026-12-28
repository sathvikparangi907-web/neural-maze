"""Record the drift test set: 100 long episodes that no model ever trains on.

    python -m data.drift_set

Every episode has the same length, so an episode that reaches the exit too early is
thrown away. The exit seeker is left out: its episodes are almost always too short.
"""
from pathlib import Path

import h5py
import numpy as np

from data.collect import MIX, play_episode
from data.merge import append, create
from game.maze_env import MazeEnv

PATH = Path("data/drift_test.h5")
SEED = 4242  # the training recording used seed 1
MIX_LONG = {bot: share for bot, share in MIX.items() if bot != "exit"}


def record_long(path, episodes, length, seed):
    rng, env = np.random.default_rng(seed), MazeEnv()
    used, visits = dict.fromkeys(MIX_LONG, 0), np.zeros(env.grid.shape, dtype=int)
    if Path(path).exists():
        raise FileExistsError(f"{path} already exists")
    with h5py.File(path, "w") as f:
        create(f)
        while sum(used.values()) < episodes:
            name = min(MIX_LONG, key=lambda b: (used[b] + 1) / MIX_LONG[b])  # the bot furthest behind its share
            episode = play_episode(env, name, rng, length, visits)
            if len(episode[0]) < length:
                continue
            append(f["episode_starts"], [len(f["frames"])])
            for key, values in zip(("frames", "actions", "state"), episode):
                append(f[key], np.array(values, dtype=f[key].dtype))
            used[name] += 1
    return used


if __name__ == "__main__":
    print("episodes per bot:", record_long(PATH, episodes=100, length=505, seed=SEED), "saved to", PATH)
