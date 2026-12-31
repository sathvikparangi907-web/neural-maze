"""Fresh starts from 2,000 real points: does a longer memory help when the 4 newest frames are ambiguous?

    python -m eval.restarts noise=checkpoints/edm_noise/last.pt:0.1 frames=checkpoints/memory_frames/last.pt:0.1

Every model gets its real past (up to 64 steps), so no errors have added up yet. The first model
is the one the others are compared with. "Ambiguous" is about the 4 newest frames; "clear earlier"
means that some 4 frames in a row during the last 64 were clear, so a longer memory could help.
"""
import argparse

import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.ambiguity import RESTART_CHECKS, Places, fresh_starts, group_difference, really_ambiguous, start_points
from eval.metrics import load_episodes, load_for_play
from eval.views import ViewLibrary, right_place
from model.dataset import CONTEXT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    real, actions, states = load_episodes(DRIFT_SET)
    e, t = start_points(len(real))
    fresh = {}
    for name, spec in (m.split("=", 1) for m in args.models):
        fresh[name] = fresh_starts(load_for_play(spec, args.steps), real, actions)
        print("played", name, flush=True)
    torch.cuda.empty_cache()

    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()  # the models are done, so there is room
    wrong = {name: ~np.stack([np.concatenate([right_place(*library.match(f, s)[:, 1:].T) for f, s in zip(
                 np.array_split(frames[:, j], 20), np.array_split(states[e, t + CONTEXT - 1 + h], 20))])
                 for j, h in enumerate(RESTART_CHECKS)], 1) for name, frames in fresh.items()}
    truly = really_ambiguous(Places(library), real, actions, states)
    unclear = truly[e, t]
    earlier = np.array([(~truly[i, max(0, k - 61) : k + 1]).any() for i, k in zip(e, t)])
    groups = {"ambiguous": unclear, "clear": ~unclear, "ambiguous, clear earlier": unclear & earlier,
              "ambiguous, never clear": unclear & ~earlier}
    np.savez("outputs/eval/restarts.npz", episode=e, start=t, truly=truly, **{f"wrong_{n}": w for n, w in wrong.items()})

    show = lambda x: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*100 * np.array(x))
    first = next(iter(wrong))
    for group, part in groups.items():
        print(f"\n{group}: {part.sum()} starts, in the wrong place (%)")
        for j, h in enumerate(RESTART_CHECKS):
            print(f"  after {h:2d} frames: " + "   ".join(f"{n} {100 * w[part, j].mean():.1f}" for n, w in wrong.items()))
        for j, h in enumerate(RESTART_CHECKS[2:], 2):
            for n, w in list(wrong.items())[1:]:
                print(f"  after {h}: {n} minus {first} {show(group_difference(w[:, j] * 1.0 - wrong[first][:, j], e, part))}")
    print("\nchange for ambiguous starts minus change for clear ones")
    for j, h in enumerate(RESTART_CHECKS[2:], 2):
        for n, w in list(wrong.items())[1:]:
            print(f"  after {h}: {n} {show(group_difference(w[:, j] * 1.0 - wrong[first][:, j], e, unclear, ~unclear))}")
