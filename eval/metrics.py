"""How long does a model stay right when it runs on its own output?

    python -m eval.metrics baseline=checkpoints/baseline/final.pt diffusion=checkpoints/edm/final.pt
    python -m eval.metrics --set val noise_0.1=checkpoints/edm_noise/last.pt:0.1    # context noise 0.1

Every episode starts from 4 real frames; then the model plays 500 steps with the recorded
actions. Scores are saved per episode in outputs/eval/<set>/ and used again next time.
The pictures are compared without the top rows, where some models have a compass strip. "Compass
right": the AI's own strip shows the true direction, at most one turn (4.5 degrees) off.
Lost = the first of at least 5 frames in a row in the wrong place, within the first 200 frames.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.views import VALID, ViewLibrary, right_place
from game.compass import ROWS, add_compass, read_compass
from game.maze_env import TURN_DEGREES
from model.dataset import CONTEXT
from sample import rollout
from train import load_model

FRAMES, VIEW_EVERY = 500, 10
HOLD, LOST_WITHIN = 5, 200  # every one of the first 200 frames is checked to find where a model gets lost
SCORES = {"psnr": "PSNR (dB)", "lpips": "LPIPS", "valid": "Valid view (%)", "right": "Right place (%)"}


def load_episodes(path, chosen=None, length=CONTEXT + FRAMES):
    """The first `length` frames, actions and states of every episode that is long enough."""
    with h5py.File(path) as f:
        starts = f["episode_starts"][:]
        ends = np.append(starts[1:], len(f["frames"]))
        chosen = range(len(starts)) if chosen is None else chosen
        parts = [slice(starts[e], starts[e] + length) for e in chosen if ends[e] - starts[e] >= length]
        return tuple(np.stack([f[key][p] for p in parts]) for key in ("frames", "actions", "state"))


def to_model(frames, device):
    """uint8 (B, 64, 64, 3) -> [-1, 1] (B, 3, 64, 64)"""
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


def start_frames(model, frames, states):
    """The real frames a model starts from, with the compass strip if it was trained with one."""
    frames = frames[:, :CONTEXT]
    return add_compass(frames, states[:, :CONTEXT, 2]) if getattr(model, "compass", False) else frames


def load_for_play(spec, steps, compass=False):
    """'path' or 'path:context noise level' -> model ready to play. compass: the caller uses start_frames."""
    path, _, level = spec.partition(":")
    model = load_model(path, "cuda")
    if model.compass and not compass:
        raise ValueError(f"{path} needs start frames with a compass strip, which this script does not give it")
    model.sampling_steps, model.play_noise = steps, float(level or 0)  # the baseline ignores both
    return model


def load_lpips(device="cuda"):
    import lpips
    net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
    # An old file format that needs weights_only=False. It is part of the installed lpips package.
    weights = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
    net = net.eval().to(device)
    return lambda a, b: net(a, b).flatten()


def first_lost(right, hold=HOLD):
    """Per episode (row), the first frame of at least `hold` wrong ones in a row, or -1."""
    wrong = np.lib.stride_tricks.sliding_window_view(~right, hold, axis=1).all(-1)
    return np.where(wrong.any(1), wrong.argmax(1), -1)


def typical_lost(lost):
    """The median frame number (counting from 1); an episode that is never lost counts as very late."""
    return np.median(np.where(lost < 0, np.inf, lost + 1))


@torch.no_grad()
def evaluate(model, frames, actions, states, library, lpips, device="cuda"):
    """Per episode: psnr and lpips for every frame, the view scores for every 10th, and where it got lost."""
    torch.manual_seed(0)
    given = start_frames(model, frames, states)
    context = torch.cat([to_model(given[:, i], device) for i in range(CONTEXT)], 1)
    keys = torch.from_numpy(actions[:, :-1].astype(np.int64)).to(device)
    psnr, similar, kept, numbers, compass = [], [], [], [], []
    with torch.autocast(device, dtype=torch.bfloat16):
        for t, guess in enumerate(rollout(model, context, keys[:, : CONTEXT - 1], keys[:, CONTEXT - 1 :])):
            guess = ((guess.clamp(-1, 1) + 1) * 127.5).round()  # score what the player would see
            real = to_model(frames[:, CONTEXT + t], device)
            if getattr(model, "compass", False):
                off = read_compass(guess.byte().permute(0, 2, 3, 1).cpu().numpy()) - np.degrees(states[:, CONTEXT + t, 2])
                compass.append(np.abs((off + 180) % 360 - 180))
            maze, real = guess[:, :, ROWS:] / 127.5 - 1, real[:, :, ROWS:]
            error = ((maze - real) ** 2).mean((1, 2, 3)).float() / 4  # /4: pixels on [0, 1]
            psnr.append(-10 * error.clamp(min=1e-6).log10())  # at most 60 dB, or one perfect frame would be infinite
            similar.append(lpips(maze, real).float())
            if t < LOST_WITHIN or (t + 1) % VIEW_EVERY == 0:
                numbers.append(t + 1)
                kept.append((guess.byte().permute(0, 2, 3, 1).cpu().numpy(), states[:, CONTEXT + t]))
    # In parts of 500: comparing all 23,000 frames with every view at once does not fit on the GPU.
    shown, truth = (np.concatenate(k) for k in zip(*kept))
    view = np.concatenate([library.match(shown[i : i + 500], truth[i : i + 500]) for i in range(0, len(shown), 500)])
    view = view.reshape(len(kept), len(frames), 3).swapaxes(0, 1)
    numbers = np.array(numbers)
    return {"psnr": torch.stack(psnr, 1).cpu().numpy(), "lpips": torch.stack(similar, 1).cpu().numpy(),
            "view": view[:, numbers % VIEW_EVERY == 0],
            "lost": first_lost(right_place(*np.moveaxis(view[:, numbers <= LOST_WITHIN, 1:], -1, 0)))} | ({"compass": np.stack(compass, 1)} if compass else {})


def score_real(shown, frames, states, library, lpips):
    """The same scores for real frames `shown` instead of a model's."""
    class Player:
        t = CONTEXT

        def predict(self, context, action):
            self.t += 1
            return to_model(shown[:, self.t - 1], "cuda")

    return evaluate(Player(), frames, np.zeros(frames.shape[:2]), states, library, lpips)


def curves(result):
    """Episode x frame, for all four scores."""
    distance, cells, degrees = np.moveaxis(result["view"], -1, 0)
    return {"psnr": result["psnr"], "lpips": result["lpips"], "valid": 100.0 * (distance <= VALID),
            "right": 100.0 * right_place(cells, degrees)}


def difference(a, b, seed=0):
    """Mean of a - b over the same episodes, with a 95% interval (episodes drawn again 10,000 times)."""
    d = a.mean(1) - b.mean(1)
    again = d[np.random.default_rng(seed).integers(len(d), size=(10_000, len(d)))].mean(1)
    return d.mean(), *np.quantile(again, [0.025, 0.975])


def lost_difference(a, b, seed=0):
    """Median first lost frame of a minus that of b, with a 95% interval over the same episodes."""
    pick = np.random.default_rng(seed).integers(len(a), size=(10_000, len(a)))
    a, b = (np.where(x < 0, 10**6, x + 1) for x in (a, b))  # never lost = very late
    again = np.median(a[pick], axis=1) - np.median(b[pick], axis=1)
    return np.median(a) - np.median(b), *np.quantile(again, [0.025, 0.975])


def table(results):
    at = (10, 50, 100, 500)
    head = ["frames 1-500", "PSNR", "LPIPS", "valid %", *(f"@{n}" for n in at), "right place %", *(f"@{n}" for n in at),
            "first lost (median frame)", "compass right %", *(f"@{n}" for n in at)]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, result in results.items():
        c, lost = {k: v.mean(0) for k, v in curves(result).items()}, typical_lost(result["lost"])
        cells = [f"{c['psnr'].mean():.1f}", f"{c['lpips'].mean():.3f}"]
        for k in ("valid", "right"):
            cells += [f"{c[k].mean():.1f}", *(f"{c[k][n // VIEW_EVERY - 1]:.0f}" for n in at)]
        cells.append(f"{lost:g}" if np.isfinite(lost) else "never")
        if "compass" in result:
            good = 100.0 * (result["compass"] <= TURN_DEGREES)
            cells += [f"{good.mean():.1f}", *(f"{good[:, n - 1].mean():.0f}" for n in at)]
        else:
            cells += ["-"] * 5
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(results, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, line = "#191919", "#666666", "#e7e7e7"
    colours = iter(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"])
    style = {name: {"color": soft, "linestyle": ":" if name == "real" else "--", "linewidth": 1.5}
             if name.startswith("real") else {"color": next(colours), "linewidth": 2} for name in results}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    fig.suptitle(title, color=ink, fontsize=14, x=0.01, ha="left")
    note = {"psnr": "higher is better", "lpips": "lower is better", "valid": "looks like some real view",
            "right": "best match within 0.5 cells and 15 degrees of the truth"}
    for ax, (key, label) in zip(axes.flat, SCORES.items()):
        for name, result in results.items():
            if name == "real" and key in ("psnr", "lpips"):
                continue  # perfect by definition; it would squash the other lines
            y = curves(result)[key].mean(0)
            x = np.arange(1, FRAMES + 1) if len(y) == FRAMES else np.arange(1, len(y) + 1) * VIEW_EVERY
            ax.plot(x, y, label=name, **style[name])
        ax.set_title(f"{label}: {note[key]}", color=ink, fontsize=11, loc="left")
        ax.set_xlabel("frame number", color=soft)
        ax.set_xlim(0, FRAMES)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(line)
        ax.tick_params(colors=soft, length=0)
        ax.grid(axis="y", color=line, linewidth=0.8)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="outside lower center", ncols=len(results), frameon=False)
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--set", choices=["drift", "val"], default="drift")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    out = Path("outputs/eval") / args.set
    out.mkdir(parents=True, exist_ok=True)
    val = json.loads(Path("data/splits.json").read_text())["val"]
    frames, actions, states = load_episodes(DRIFT_SET) if args.set == "drift" else load_episodes("data/maze_500k.h5", val)
    title = f"{len(frames)} {'drift test' if args.set == 'drift' else 'validation'} episodes, {args.steps} sampling steps"
    print(title, flush=True)

    jobs = {"real": None, "real, other episode": None} | dict(m.split("=", 1) for m in args.models)
    results, library, lpips = {}, None, None
    for name, spec in jobs.items():
        # The file remembers what was scored, so a changed checkpoint or setting is never mixed up.
        key = str(["maze part", spec, args.steps, Path(spec.partition(":")[0]).stat().st_mtime] if spec else ["maze part", name])
        file = out / f"{name.replace(', ', '_').replace(' ', '_')}.npz"
        if not (file.exists() and str(np.load(file)["key"]) == key):
            if not library:
                library, lpips = ViewLibrary(cache="data/view_library.npy"), load_lpips()
                library.views = torch.from_numpy(library.views).cuda()  # 1.7 GB; much faster than sending it every time
            if spec:
                result = evaluate(load_for_play(spec, args.steps, compass=True), frames, actions, states, library, lpips)
            else:
                result = score_real(frames if name == "real" else np.roll(frames, 1, axis=0), frames, states, library, lpips)
            np.savez(file, key=key, **result)
            print("scored", name, flush=True)
        results[name] = np.load(file)
    text = table(results)
    print(text)
    (out / "table.md").write_text(f"{title}\n\n{text}\n")
    plot(results, out / "drift.png", title)
    names = [n for n, spec in jobs.items() if spec]
    if len(names) > 1:
        print("\ndifferences (95% interval over episodes; no 0 inside = a real difference)")
        for other, name in combinations(names, 2):
            a, b = curves(results[name]), curves(results[other])
            print(f"  {name} minus {other}: ", "  ".join(f"{k} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  for k in SCORES for m, lo, hi in [difference(a[k], b[k])]),
                  "  first lost {:+g} [{:+g}, {:+g}]".format(*lost_difference(results[name]["lost"], results[other]["lost"])))
    print("saved", out / "drift.png")
