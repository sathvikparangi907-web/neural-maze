"""Record bots playing the maze.

    python -m data.collect --frames 50000 --out data/small.h5 --seed 0

frames[i] is what the player sees, actions[i] is what it does next, and frames[i + 1]
is the result. The last frame of an episode has action -1. The same seed and number of
workers always give the same data.

Starts and targets are the cells visited least so far, so every cell is well covered.
Each worker counts only its own visits: give each one 50,000 frames or more.
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

from data.bots import BOTS, random_pose
from data.merge import append, create, merge
from game.maze_env import MazeEnv

# Share of the recorded FRAMES per bot. (Not of episodes: the exit seeker's are short.)
# Sticky random is the only bot that often stands still or walks back; below about
# 35% those two actions fall under 8% of the data.
MIX = {"sticky": 0.38, "explorer": 0.32, "spinner": 0.15, "exit": 0.15}
EPISODE_STEPS = 600  # shorter than the game's limit, for more starts; evaluation needs 500


def play_episode(env, name, rng, max_frames, visits):
    """One episode from a random start. Returns frames, actions and states."""
    frames = [env.reset(random_pose(env.grid, rng, visits))]
    states, actions = [(env.x, env.y, env.angle)], []
    visits[int(env.y), int(env.x)] += 1
    bot, done = BOTS[name](env, rng, visits), False
    while not done and len(frames) < max_frames:
        actions.append(bot.act())
        frame, done = env.step(actions[-1])
        frames.append(frame)
        states.append((env.x, env.y, env.angle))
        visits[int(env.y), int(env.x)] += 1
    return frames, actions + [-1], states


def record(path, frames, seed, mix=MIX, episode_steps=EPISODE_STEPS):
    """Record exactly `frames` frames into one file."""
    rng, env = np.random.default_rng(seed), MazeEnv()
    used, total, visits = dict.fromkeys(mix, 0), 0, np.zeros(env.grid.shape, dtype=int)
    with h5py.File(path, "w") as f:
        create(f)
        while total < frames:
            # The next episode goes to the bot that is furthest behind its share.
            name = max(mix, key=lambda b: mix[b] * (total + 1) - used[b])
            episode = play_episode(env, name, rng, min(episode_steps + 1, frames - total), visits)
            append(f["episode_starts"], [total])
            for key, values in zip(("frames", "actions", "state"), episode):
                append(f[key], np.array(values, dtype=f[key].dtype))
            used[name] += len(episode[0])
            total += len(episode[0])


def _record_part(args):
    record(*args)


def collect(out, frames, seed, workers, mix=MIX, episode_steps=EPISODE_STEPS):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; delete it or choose another name")
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [out.with_name(f"{out.stem}.part{w}.h5") for w in range(workers)]
    sizes = [frames // workers + (w < frames % workers) for w in range(workers)]
    jobs = [(p, n, [seed, w], mix, episode_steps) for w, (p, n) in enumerate(zip(parts, sizes))]
    if workers == 1:
        _record_part(jobs[0])
        parts[0].rename(out)
        return
    with Pool(workers) as pool:
        pool.map(_record_part, jobs)
    merge(parts, out)
    for part in parts:
        part.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=50_000)
    ap.add_argument("--out", type=Path, default=Path("data/small.h5"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    start = time.time()
    collect(args.out, args.frames, args.seed, args.workers)
    print(f"saved {args.frames} frames to {args.out} ({args.out.stat().st_size / 1e6:.0f} MB, "
          f"{time.time() - start:.0f} s)")
