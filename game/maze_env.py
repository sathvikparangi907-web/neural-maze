"""A simple raycaster: draws what the player sees as a 64x64 picture.

`python -m game.maze_env` saves 4 views next to the top-down map.
Written to be easy to read; the fast version comes in step 2.4.
"""
import math
from pathlib import Path

import numpy as np

from game.maps import COLOURS, FLOOR, MAZE, draw_map

SIZE = 64
FOV = math.radians(66)
CEILING, FLOOR_COLOUR = (60, 60, 75), (115, 105, 95)


def cast_ray(grid, x, y, angle):
    """Follow one ray to the first wall (DDA). Returns (distance, wall type, side hit).

    The side is "EW" for a wall's east/west face and "NS" for its north/south face.
    """
    dx = math.cos(angle) or 1e-12  # never exactly 0, so we can divide by it
    dy = math.sin(angle) or 1e-12
    col, row = int(x), int(y)
    step_col, step_row = (1 if dx > 0 else -1), (1 if dy > 0 else -1)

    # Distance along the ray from one vertical (or horizontal) grid line to the next.
    gap_x, gap_y = abs(1 / dx), abs(1 / dy)
    # Distance along the ray to the first vertical (or horizontal) grid line.
    next_x = (col + 1 - x if dx > 0 else x - col) * gap_x
    next_y = (row + 1 - y if dy > 0 else y - row) * gap_y

    while True:
        if next_x < next_y:  # the vertical line is closer: move one column
            distance, side = next_x, "EW"
            next_x += gap_x
            col += step_col
        else:                # the horizontal line is closer: move one row
            distance, side = next_y, "NS"
            next_y += gap_y
            row += step_row
        if grid[row, col] != FLOOR:
            return distance, int(grid[row, col]), side


def render(grid, x, y, angle):
    """Draw the view from (x, y) looking along angle, one ray per screen column."""
    frame = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    frame[: SIZE // 2] = CEILING
    frame[SIZE // 2 :] = FLOOR_COLOUR
    for column in range(SIZE):
        # Columns are evenly spaced on a flat screen (-1 = left edge, 1 = right edge).
        # Equal angles between rays would bend the walls slightly.
        across = 2 * (column + 0.5) / SIZE - 1
        offset = math.atan(across * math.tan(FOV / 2))
        distance, wall, side = cast_ray(grid, x, y, angle + offset)
        straight = distance * math.cos(offset)  # perpendicular distance: no fisheye

        height = min(SIZE, int(SIZE / straight))
        top = (SIZE - height) // 2
        brightness = 1 / (1 + 0.15 * straight) * (0.7 if side == "NS" else 1.0)
        frame[top : top + height, column] = np.array(COLOURS[wall]) * brightness
    return frame


def save_views(poses, folder=Path("outputs/game")):
    """Save each view scaled up 8x, plus one picture with all of them next to the map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    poses = {name: (x, y, math.radians(degrees)) for name, (x, y, degrees) in poses.items()}
    fig, axes = plt.subplot_mosaic([["map", "map", "A", "B"], ["map", "map", "C", "D"]],
                                   figsize=(15, 7.5), layout="constrained")
    draw_map(axes["map"], MAZE, poses)
    for name, pose in poses.items():
        big = render(MAZE, *pose).repeat(8, axis=0).repeat(8, axis=1)  # 512x512
        plt.imsave(folder / f"view_{name}.png", big)
        axes[name].imshow(big)
        axes[name].set_title(f"View {name}")
        axes[name].axis("off")
    fig.savefig(folder / "views_and_map.png", dpi=100)
    print("saved", folder / "views_and_map.png")


if __name__ == "__main__":
    from tests.poses import POSES
    save_views(POSES)
