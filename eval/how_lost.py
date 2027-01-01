"""Does a model get lost by a slow slide or a sudden jump?   python -m eval.how_lost checkpoints/edm_noise/last.pt:0.1

How far off its pictures are in the 10 frames before it gets lost (100 drift episodes, 120 frames).
1 is the limit of "right place": 0.5 cells or 15 degrees. Of several equally good matches the one
nearest to the truth counts, so an error can stay hidden while the view fits many places.
"""
import argparse

import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.ambiguity import play
from eval.metrics import first_lost, load_episodes, load_for_play
from eval.views import NEAR_CELLS, NEAR_DEGREES, ViewLibrary
from game.maze_env import LEFT, RIGHT
from model.dataset import CONTEXT

FRAMES, BEFORE = 120, 10

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="checkpoint or checkpoint:context_noise_level")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    real, actions, states = load_episodes(DRIFT_SET)
    made = play(load_for_play(args.model, args.steps), real[:, :CONTEXT], actions[:, : CONTEXT - 1 + FRAMES])
    torch.cuda.empty_cache()
    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()
    match = np.stack([library.match(f, s) for f, s in zip(made, states[:, CONTEXT : CONTEXT + FRAMES])])
    off = np.maximum(match[..., 1] / NEAR_CELLS, match[..., 2] / NEAR_DEGREES)
    lost = first_lost(off <= 1)
    who = np.flatnonzero(lost >= BEFORE)
    around = np.stack([off[i, lost[i] - BEFORE : lost[i] + 1] for i in who])
    print(f"{len(who)} losses with {BEFORE} frames before them. Median error in those frames, then in the first lost one:")
    print(np.round(np.median(around, 0), 2))
    print(f"already over half the limit one frame before: {100 * (around[:, -2] > 0.5).mean():.0f}%")
    print(f"a jump, from under half the limit to over 3 times: {100 * ((around[:, -2] <= 0.5) & (around[:, -1] > 3)).mean():.0f}%")
    keys = actions[:, CONTEXT - 1 : CONTEXT - 1 + FRAMES]
    turning = np.isin(keys, (LEFT, RIGHT))
    print(f"turning when it got lost: {100 * turning[who, lost[who]].mean():.0f}% (of all steps: {100 * turning.mean():.0f}%)")
