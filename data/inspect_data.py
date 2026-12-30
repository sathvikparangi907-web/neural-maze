"""Check a recording: python -m data.inspect_data data/small.h5

Prints action and cell coverage against the targets in CLAUDE.md, and saves
coverage.png (heatmap, actions, view angles) and 10 random clips as GIFs.
(Not called inspect.py: that name would hide Python's own inspect module.)
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from game.maps import FLOOR, MAZE

ACTIONS = ["none", "forward", "back", "left", "right"]
CELL_TARGET, ACTION_TARGET = 1.0, 8.0  # percent of frames, from CLAUDE.md
CLIP_FRAMES = 60                       # 3 seconds


def coverage(state, actions):
    """Percent of frames spent in each cell, and percent of each action."""
    cells = np.zeros(MAZE.shape)
    np.add.at(cells, (state[:, 1].astype(int), state[:, 0].astype(int)), 1)
    counts = np.bincount(actions[actions >= 0], minlength=5)
    return 100 * cells / len(state), 100 * counts / counts.sum()


def save_report(path, cells, actions, angles, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, soft, line, blue = "#191919", "#666666", "#e7e7e7", "#257de0"
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplot_mosaic([["map", "actions"], ["map", "angles"]], figsize=(14, 7.5),
                                 width_ratios=[1.25, 1], layout="constrained")
    fig.suptitle(title, color=ink, fontsize=14, x=0.01, ha="left")

    floor = MAZE == FLOOR
    image = ax["map"].imshow(np.where(floor, cells, np.nan), cmap=ramp, vmin=0)
    ax["map"].set_facecolor("#c9c9c9")
    for row, col in np.argwhere(floor):
        value, low = cells[row, col], cells[row, col] < CELL_TARGET
        dark = value > 0.55 * image.get_clim()[1]
        ax["map"].text(col, row, f"{value:.1f}" + ("\nlow" if low else ""), ha="center", va="center",
                       fontsize=9, color="white" if dark else ink, weight="bold" if low else "normal")
    ax["map"].set_xticks(np.arange(12) - 0.5, minor=True)
    ax["map"].set_yticks(np.arange(12) - 0.5, minor=True)
    ax["map"].grid(which="minor", color="white", linewidth=2)
    ax["map"].tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax["map"].set_title(f"Percent of frames in each cell (target {CELL_TARGET:.0f}% or more; grey = wall)",
                        color=ink, fontsize=11, loc="left")

    bars = ax["actions"].bar(ACTIONS, actions, width=0.55, color=blue)
    ax["actions"].bar_label(bars, fmt="%.1f%%", color=ink, padding=3)
    ax["actions"].axhline(ACTION_TARGET, color=soft, linewidth=1, linestyle="--")
    ax["actions"].text(4.4, ACTION_TARGET, f"target {ACTION_TARGET:.0f}%", color=soft, fontsize=9, va="bottom")
    ax["actions"].set_xlim(-0.5, 5.1)
    ax["actions"].set_title("Percent of steps with each action", color=ink, fontsize=11, loc="left")

    degrees = np.degrees(angles) % 360
    ax["angles"].hist(degrees, bins=36, range=(0, 360), weights=np.full(len(degrees), 100 / len(degrees)),
                      color=blue, rwidth=0.88)
    ax["angles"].axhline(100 / 36, color=soft, linewidth=1, linestyle="--")
    ax["angles"].text(364, 100 / 36, "if even", color=soft, fontsize=9, va="bottom")
    ax["angles"].set_xlim(-5, 402)
    ax["angles"].set_xticks([0, 90, 180, 270, 360], ["0° east", "90° south", "180° west", "270° north", "360°"])
    ax["angles"].set_title("Percent of frames by view angle (10° bins)", color=ink, fontsize=11, loc="left")
    for name in ("actions", "angles"):
        ax[name].spines[["top", "right", "left"]].set_visible(False)
        ax[name].spines["bottom"].set_color(line)
        ax[name].tick_params(colors=soft, length=0)
        ax[name].grid(axis="y", color=line, linewidth=0.8)
        ax[name].set_axisbelow(True)
        ax[name].margins(y=0.15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_gif(path, frames, scale=4):
    # One palette for the whole GIF and no dithering: 4 times smaller than PIL's default.
    palette = Image.fromarray(frames.reshape(-1, *frames.shape[2:])).quantize(256, dither=Image.Dither.NONE)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE)
              .resize((f.shape[1] * scale, f.shape[0] * scale), Image.Resampling.NEAREST) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=50, loop=0)


def inspect(path, out, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(path) as f:
        state, actions, starts = f["state"][:], f["actions"][:], f["episode_starts"][:]
        lengths = np.diff(np.append(starts, len(state)))
        cells, action_share = coverage(state, actions)
        print(f"{len(state)} frames, {len(starts)} episodes, mean length {lengths.mean():.0f}")

        print(f"actions (target {ACTION_TARGET:.0f}% or more):")
        for name, share, count in zip(ACTIONS, action_share, np.bincount(actions[actions >= 0], minlength=5)):
            print(f"  {name:8s}{count:7d} {share:5.1f}%  {'ok' if share >= ACTION_TARGET else 'LOW'}")
        low = [(int(r), int(c)) for r, c in np.argwhere((MAZE == FLOOR) & (cells < CELL_TARGET))]
        shares = cells[MAZE == FLOOR]
        print(f"cells: {len(shares) - len(low)} of {len(shares)} reach {CELL_TARGET:.0f}%, "
              f"lowest {shares.min():.2f}%, highest {shares.max():.2f}%")
        if low:
            print("  LOW (row, col):", *(f"{c}={cells[c]:.2f}%" for c in sorted(low, key=lambda c: cells[c])))
        angle_bins = 100 * np.histogram(np.degrees(state[:, 2]) % 360, bins=36, range=(0, 360))[0] / len(state)
        print(f"view angles: {angle_bins.min():.1f}% to {angle_bins.max():.1f}% per 10 degrees (even = 2.8%)")

        save_report(out / "coverage.png", cells, action_share, state[:, 2],
                    f"{Path(path).name}: {len(state):,} frames, {len(starts)} episodes")
        rng = np.random.default_rng(seed)
        long_enough = np.flatnonzero(lengths >= CLIP_FRAMES)
        for i, e in enumerate(rng.choice(long_enough, size=10, replace=len(long_enough) < 10)):
            first = starts[e] + rng.integers(lengths[e] - CLIP_FRAMES + 1)
            save_gif(out / f"clip_{i:02d}.gif", f["frames"][first : first + CLIP_FRAMES])
    print("saved coverage.png and 10 clips to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    inspect(args.path, Path("outputs/data") / args.path.stem)
