"""The fixed maze. Run `python -m game.maps` to save a top-down picture of it."""
import math
from pathlib import Path

import numpy as np

FLOOR, EXIT = 0, 9
SYMBOLS = {".": FLOOR, "1": 1, "2": 2, "3": 3, "4": 4, "E": EXIT}

# RGB for each wall type and the exit
COLOURS = {1: (220, 50, 50), 2: (50, 200, 70), 3: (60, 90, 230), 4: (235, 200, 40), EXIT: (230, 60, 220)}

START = (1.5, 2.5, 0.0)  # x, y, angle in radians: 0 = east, turning right increases it


def parse_map(lines):
    """Turn rows of symbols into a grid of numbers. Cells are read as grid[row, col] = grid[y, x]."""
    if len({len(line) for line in lines}) != 1:
        raise ValueError("all rows must have the same length")
    unknown = set("".join(lines)) - set(SYMBOLS)
    if unknown:
        raise ValueError(f"unknown map symbols: {sorted(unknown)}")
    grid = np.array([[SYMBOLS[s] for s in line] for line in lines], dtype=np.int8)
    border = np.concatenate([grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    if np.isin(border, (FLOOR, EXIT)).any():
        raise ValueError("the outer border must be solid wall, or rays would leave the map")
    return grid


MAZE = parse_map([
    "111111222222",
    "1....1.....2",  # first room: columns 1-4, rows 1-3
    "1......222.2",
    "1....1.2...2",
    "11.111.2.222",
    "3......2...4",
    "3.3333.444.4",
    "3.3....444.4",
    "3.3.33.....4",  # second room: columns 6-10, rows 8-10
    "3.3..3.....4",  # dead end at column 4
    "3...33....E4",
    "333333444444",
])


def draw_map(ax, grid, players):
    """Draw the grid from above. players: name -> (x, y, angle in radians)."""
    image = np.full((*grid.shape, 3), 235, dtype=np.uint8)
    for wall, colour in COLOURS.items():
        image[grid == wall] = colour
    rows, cols = grid.shape
    ax.imshow(image, extent=(0, cols, rows, 0))
    ax.set_xticks(range(cols + 1))
    ax.set_yticks(range(rows + 1))
    ax.grid(color="black", alpha=0.15)
    row, col = np.argwhere(grid == EXIT)[0]
    ax.text(col + 0.5, row + 0.5, "EXIT", ha="center", va="center", fontsize=8, weight="bold")
    for name, (x, y, angle) in players.items():
        dx, dy = math.cos(angle), math.sin(angle)
        ax.arrow(x, y, 0.55 * dx, 0.55 * dy, width=0.09, head_width=0.35, color="black", zorder=3)
        ax.plot(x, y, "o", color="black", markersize=7)
        ax.text(x - 0.45 * dx, y - 0.45 * dy, name, ha="center", va="center", fontsize=12, weight="bold")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path("outputs/game/map.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_map(ax, MAZE, {"": START})
    ax.set_title("Maze from above (arrow = start)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)
