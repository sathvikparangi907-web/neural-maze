"""Do the longer-memory models use their memory? Swap only the older part and see what changes.

    python -m eval.memory_use "Model 1=checkpoints/memory_frames/last.pt:0.1" "Model 2=checkpoints/memory_actions/last.pt:0.1"

From 1,300 real points with 64 real steps before them. "Older" is everything before the 4 newest
frames and the 3 keys between them; it is replaced with the same part of another episode. The
random numbers are the same each time, so any change comes from the swap.
Needs outputs/eval/restarts.npz (python -m eval.restarts) for which points are ambiguous.
"""
import argparse

import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.ambiguity import PAST, group_difference, play, start_points, with_past
from eval.metrics import load_episodes, load_for_play
from eval.views import ViewLibrary, right_place
from model.dataset import CONTEXT

OLD, NEW = slice(0, PAST + 1 - CONTEXT), slice(PAST + 1 - CONTEXT, None)
LATER = 10  # also played on for this many steps


def other_past(real, actions, e, t, steps, frames_from=slice(0), keys_from=slice(0)):
    """The real past as in with_past, with these parts of it taken from another episode."""
    frames, keys = with_past(real, actions, e, t, steps)
    other_frames, other_keys = with_past(real, actions, (e + len(real) // 3) % len(real), t, steps)
    frames[:, frames_from], keys[:, keys_from] = other_frames[:, frames_from], other_keys[:, keys_from]
    return frames, keys


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint:context_noise_level")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    real, actions, states = load_episodes(DRIFT_SET)
    e, t = start_points(len(real))
    unclear = np.load("outputs/eval/restarts.npz")["truly"][e, t]
    full = t + CONTEXT - 1 >= PAST  # the whole memory is real, nothing repeated
    e, t, unclear = e[full], t[full], unclear[full]
    parts = np.array_split(np.arange(len(e)), 10)
    truth = real[e, t + CONTEXT]

    def pictures(model, steps, seed=0, new_key=False, **swap):
        out = []
        for p in parts:
            frames, keys = other_past(real, actions, e[p], t[p], steps, **swap)
            if new_key:  # the key pressed now becomes the next one in the list
                keys[:, PAST] = (keys[:, PAST] + 1) % 5
            out.append(play(model, frames, keys, seed)[:, -1])
        return np.concatenate(out)

    print(f"{unclear.sum()} ambiguous and {(~unclear).sum()} clear points")
    print("next picture: mean change per pixel (0-255), and mean error against the real one")
    print("| | change, ambiguous | change, clear | error, ambiguous | error, clear |\n|---|---|---|---|---|")
    later = {}
    for name, spec in (m.split("=", 1) for m in args.models):
        model = load_for_play(spec, args.steps)
        swaps = {"older frames": {"frames_from": OLD}}
        if model.past_actions:
            swaps |= {"older keys": {"keys_from": OLD}, "older frames and keys": {"frames_from": OLD, "keys_from": OLD}}
        checks = {"nothing": {}, "nothing, other random numbers": {"seed": 1}, "key pressed now": {"new_key": True},
                  "4 newest frames": {"frames_from": NEW}}
        normal = pictures(model, 1).astype(int)
        for what, swap in (checks | swaps).items():
            shown = pictures(model, 1, **swap).astype(int)
            change, error = (np.abs(shown - x).mean((1, 2, 3)) for x in (normal, truth.astype(int)))
            cells = [x[g].mean() for x in (change, error) for g in (unclear, ~unclear)]
            print(f"| {name}: {what} | " + " | ".join(f"{c:.2f}" for c in cells) + " |", flush=True)
        for what, swap in ({"nothing": {}} | swaps).items():
            later[name, what] = pictures(model, LATER, **swap)
        del model
    torch.cuda.empty_cache()

    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()
    wrong = {k: ~np.concatenate([right_place(*library.match(f, s)[:, 1:].T) for f, s in
                                 zip(np.array_split(v, 5), np.array_split(states[e, t + CONTEXT - 1 + LATER], 5))])
             for k, v in later.items()}
    print(f"\nin the wrong place after {LATER} steps, and the difference with nothing swapped [95% interval]")
    print("| | ambiguous | clear | difference, ambiguous | difference, clear |\n|---|---|---|---|---|")
    for (name, what), w in wrong.items():
        d = w * 1.0 - wrong[name, "nothing"]
        cells = [f"{100 * w[g].mean():.1f}%" for g in (unclear, ~unclear)]
        cells += ["{:+.1f} [{:+.1f}, {:+.1f}]".format(*100 * np.array(group_difference(d, e, g))) for g in (unclear, ~unclear)]
        print(f"| {name}: {what} | " + " | ".join(cells) + " |")
