"""Smooth movement: does the model's own view change the way the keys say it should?

    python -m eval.smooth "context noise=checkpoints/edm_noise/last.pt:0.1" ...
    python -m eval.smooth --set val          # only the checks on real frames

Compares two of the model's own pictures, 10 steps apart. Every place that fits the first one is
moved along with the 10 keys, by the rules of the real game (walls included). The movement is
smooth if one of the places that fit the second picture is where that leads. The true position is
never used, so a model that is lost but moves properly still scores well: this is not a
replacement for "right place" (eval/metrics.py), which is printed next to it.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.drift_set import PATH as DRIFT_SET
from eval.ambiguity import Places
from eval.metrics import FRAMES, curves, difference, load_episodes, load_for_play, start_frames, to_model
from eval.views import DIRECTIONS, SPACING, TIE, VALID, ViewLibrary
from game.maze_env import BACK, FORWARD, LEFT, RIGHT
from model.dataset import CONTEXT
from sample import rollout

EVERY = 10
OFF_CELLS, OFF_DEGREES = 0.2, 6.0  # allowed error; chosen on real validation frames
SMOOTH, BROKEN, WRONG = range(3)   # broken: one of the two pictures is not a valid view


def smooth(places, frames, actions, off_cells=OFF_CELLS, off_degrees=OFF_DEGREES):
    """frames: one episode, every 10th picture (n + 1). actions: all keys between them (10 n). Returns n verdicts."""
    d = places.distances(frames)
    best = d.min(1).values
    fits, valid = d <= best[:, None] + TIE, best <= VALID
    n, (rows, columns) = len(frames) - 1, places.point_at.shape
    c, a = round(off_cells / SPACING), round(off_degrees * DIRECTIONS / 360)
    # Every place that fits the first picture of a move, moved along with the 10 keys of that move.
    move, start = fits[:-1].nonzero().T
    x, y, angle = places.x[start], places.y[start], places.angle[start]
    for keys in torch.as_tensor(np.asarray(actions)[: n * EVERY], device=places.device).view(n, EVERY).T:
        x, y, angle = places.move(x, y, angle, keys[move])
    # Mark all places that fit the second picture on a (direction, y, x) grid, a little widened.
    there = torch.zeros(n, DIRECTIONS, rows, columns, device=places.device, dtype=torch.float16)
    end, fit = fits[1:].nonzero().T
    there[end, fit % DIRECTIONS, places.grid(places.y[fit]), places.grid(places.x[fit])] = 1
    there = torch.cat([there[:, -a:], there, there[:, :a]], 1)  # directions go round: 359 degrees is next to 0
    there = F.max_pool3d(there, (2 * a + 1, 1, 1), stride=1)
    there = F.max_pool3d(there, (1, 2 * c + 1, 2 * c + 1), stride=1, padding=(0, c, c))
    turn = (torch.rad2deg(angle) * DIRECTIONS / 360).round().long() % DIRECTIONS
    row, column = (((v - 1) / SPACING).round().long() for v in (y, x))
    met = torch.zeros(n, dtype=torch.bool, device=places.device)
    met[move[there[move, turn, row, column] > 0]] = True
    return np.where(~(valid[:-1] & valid[1:]).cpu().numpy(), BROKEN, np.where(met.cpu().numpy(), SMOOTH, WRONG))


@torch.no_grad()
def play(model, frames, actions, states):
    """The same play as in eval/metrics.py. Keeps the last real frame and every 10th made one."""
    torch.manual_seed(0)
    frames = start_frames(model, frames, states)
    context = torch.cat([to_model(frames[:, i], "cuda") for i in range(CONTEXT)], 1)
    keys = torch.from_numpy(actions[:, :-1].astype(np.int64)).cuda()
    kept = [frames[:, CONTEXT - 1]]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for t, f in enumerate(rollout(model, context, keys[:, : CONTEXT - 1], keys[:, CONTEXT - 1 :]), 1):
            if t % EVERY == 0:
                kept.append(((f.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.stack(kept, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--set", choices=["drift", "val"], default="drift")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    out = Path("outputs/eval") / args.set
    val = json.loads(Path("data/splits.json").read_text())["val"]
    frames, actions, states = load_episodes(DRIFT_SET) if args.set == "drift" else load_episodes("data/maze_500k.h5", val)
    keys, real = actions[:, CONTEXT - 1 : -1], frames[:, CONTEXT - 1 :: EVERY]
    opposite = np.array([0, BACK, FORWARD, RIGHT, LEFT])

    shown = {"real": (real, keys), "real, opposite keys": (real, opposite[keys]),
             "real, never moving": (np.repeat(real[:, :1], real.shape[1], 1), keys),
             "real, places mixed": (np.stack([np.roll(real[:, i], i, 0) for i in range(real.shape[1])], 1), keys)}
    names = []
    for name, spec in (m.split("=", 1) for m in args.models):
        file = out / f"pictures_{name.replace(' ', '_')}.npz"  # playing takes minutes, so the pictures are kept
        key = str([spec, args.steps, Path(spec.partition(":")[0]).stat().st_mtime])
        if not (file.exists() and str(np.load(file)["key"]) == key):
            np.savez(file, key=key, pictures=play(load_for_play(spec, args.steps, compass=True), frames, actions, states))
            print("played", name, flush=True)
        shown[name] = np.load(file)["pictures"], keys
        names.append(name)
    del frames
    torch.cuda.empty_cache()

    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()
    places, good = Places(library), {}
    at = (10, 50, 100, 500)
    print(f"{len(keys)} episodes, {FRAMES // EVERY} moves of {EVERY} steps each")
    print("| | smooth movement % | " + " | ".join(f"@{n}" for n in at) + " | broken picture % | wrong move % | right place % |")
    print("|---" * (len(at) + 5) + "|")
    for name, (pictures, pressed) in shown.items():
        verdict = np.stack([smooth(places, p, k) for p, k in zip(pictures, pressed)])
        good[name] = 100.0 * (verdict == SMOOTH)
        cells = [f"{good[name].mean():.1f}", *(f"{good[name][:, n // EVERY - 1].mean():.0f}" for n in at),
                 *(f"{100 * (verdict == v).mean():.1f}" for v in (BROKEN, WRONG))]
        scored = out / f"{name.replace(' ', '_')}.npz"
        right = f"{curves(np.load(scored))['right'].mean():.1f}" if name in names and scored.exists() else ""
        print(f"| {name} | " + " | ".join(cells) + f" | {right} |", flush=True)
    np.savez(out / "smooth.npz", **good)
    for other, name in combinations(names, 2):
        print("{} minus {}: {:+.1f} [{:+.1f}, {:+.1f}]".format(name, other, *difference(good[name], good[other])))
