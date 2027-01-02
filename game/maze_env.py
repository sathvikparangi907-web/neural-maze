"""The maze game: movement, collisions and what the player sees as a 64x64 picture.

`render` is the simple, readable renderer. `render_fast` draws exactly the same
picture much faster, and is the one the game uses.

    python -m game.maze_env           # save 4 views next to the top-down map
    python -m game.maze_env --speed   # frames per second of both renderers
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from game.compass import add_compass
from game.maps import COLOURS, EXIT, FLOOR, MAZE, START, draw_map

SIZE = 64
FOV = math.radians(66)
CEILING, FLOOR_COLOUR = (60, 60, 75), (115, 105, 95)

NONE, FORWARD, BACK, LEFT, RIGHT = range(5)
STEP_SIZE = 0.12          # cells per step
TURN_DEGREES = 4.5        # per step; must divide 360 evenly
TURNS_PER_CIRCLE = round(360 / TURN_DEGREES)
MARGIN = 0.2              # closest the player can get to a wall
MAX_STEPS = 2000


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
    if grid[int(y), int(x)] == EXIT:  # the last frame of a won episode is all exit colour
        frame[:] = COLOURS[EXIT]
        return frame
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


# ---------- fast renderer: all 64 rays at once ----------

# Angle of each column's ray relative to the heading (same formula as in render).
OFFSETS = [math.atan((2 * (c + 0.5) / SIZE - 1) * math.tan(FOV / 2)) for c in range(SIZE)]
COS_OFFSETS = np.array([math.cos(o) for o in OFFSETS])
ROWS = np.arange(SIZE)[:, None]
BACKGROUND = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
BACKGROUND[: SIZE // 2], BACKGROUND[SIZE // 2 :] = CEILING, FLOOR_COLOUR
COLOUR_TABLE = np.zeros((EXIT + 1, 3))
for _wall, _colour in COLOURS.items():
    COLOUR_TABLE[_wall] = _colour


def render_fast(grid, x, y, angle):
    """Same picture as render(), but every line works on all 64 rays together."""
    if grid[int(y), int(x)] == EXIT:
        return np.full((SIZE, SIZE, 3), COLOURS[EXIT], dtype=np.uint8)
    dx = np.array([math.cos(angle + o) or 1e-12 for o in OFFSETS])
    dy = np.array([math.sin(angle + o) or 1e-12 for o in OFFSETS])
    col, row, width = int(x), int(y), grid.shape[1]
    cells = grid.ravel()  # one long row: moving down one cell means +width
    cell = np.full(SIZE, row * width + col)
    step_col, step_row = np.where(dx > 0, 1, -1), np.where(dy > 0, width, -width)
    gap_x, gap_y = np.abs(1 / dx), np.abs(1 / dy)
    next_x = np.where(dx > 0, col + 1 - x, x - col) * gap_x
    next_y = np.where(dy > 0, row + 1 - y, y - row) * gap_y

    distance = np.zeros(SIZE)
    hit_ew = np.zeros(SIZE, dtype=bool)
    moving = np.ones(SIZE, dtype=bool)  # rays that have not hit a wall yet
    while moving.any():
        vertical = next_x < next_y  # the vertical grid line is closer
        distance = np.where(moving, np.minimum(next_x, next_y), distance)
        hit_ew = np.where(moving, vertical, hit_ew)
        move_x, move_y = moving & vertical, moving & ~vertical
        next_x += gap_x * move_x
        next_y += gap_y * move_y
        cell += step_col * move_x + step_row * move_y
        moving = cells[cell] == FLOOR

    straight = distance * COS_OFFSETS
    height = np.minimum(SIZE, (SIZE / straight).astype(int))
    top = (SIZE - height) // 2
    brightness = 1 / (1 + 0.15 * straight) * np.where(hit_ew, 1.0, 0.7)
    stripes = (COLOUR_TABLE[cells[cell]] * brightness[:, None]).astype(np.uint8)
    is_wall = (ROWS >= top) & (ROWS < top + height)
    return np.where(is_wall[:, :, None], stripes, BACKGROUND)


# ---------- the game ----------

class MazeEnv:
    """Call frame = reset() first, then frame, done = step(action) until done."""

    def __init__(self, grid=MAZE, compass=False):
        self.grid, self.compass = grid, compass

    def reset(self, pose=START):
        """Start a new episode at pose = (x, y, angle in radians)."""
        x, y, angle = pose
        if self._hits_wall(x, y):
            raise ValueError(f"start position ({x}, {y}) is inside or too close to a wall")
        self.x, self.y, self.start_angle = x, y, angle
        self.turns = 0  # counting whole turns means a full circle gives exactly the same angle
        self.steps = 0
        return self._look()

    def _look(self):
        frame = render_fast(self.grid, self.x, self.y, self.angle)
        return add_compass(frame, self.angle) if self.compass else frame

    @property
    def angle(self):
        return (self.start_angle + self.turns * (2 * math.pi / TURNS_PER_CIRCLE)) % (2 * math.pi)

    @property
    def at_exit(self):
        return bool(self.grid[int(self.y), int(self.x)] == EXIT)

    def step(self, action):
        """Do one action. Returns (frame, done)."""
        if action not in (NONE, FORWARD, BACK, LEFT, RIGHT):
            raise ValueError(f"unknown action: {action}")
        if action in (LEFT, RIGHT):
            self.turns = (self.turns + (1 if action == RIGHT else -1)) % TURNS_PER_CIRCLE
        elif action in (FORWARD, BACK):
            size = STEP_SIZE if action == FORWARD else -STEP_SIZE
            new_x = self.x + size * math.cos(self.angle)
            new_y = self.y + size * math.sin(self.angle)
            # Try x and y separately: if one is blocked the other still moves, so you slide.
            if not self._hits_wall(new_x, self.y):
                self.x = new_x
            if not self._hits_wall(self.x, new_y):
                self.y = new_y
        self.steps += 1
        done = self.at_exit or self.steps >= MAX_STEPS
        return self._look(), done

    def _hits_wall(self, x, y):
        """Would a player at (x, y), with the margin around them, overlap a wall?"""
        return any(self.grid[int(y + dy), int(x + dx)] not in (FLOOR, EXIT)
                   for dx in (-MARGIN, MARGIN) for dy in (-MARGIN, MARGIN))


# ---------- pictures and timing ----------

def measure_speed(seconds=2.0):
    """Frames per second on one CPU core, over random positions in the maze."""
    rng = np.random.default_rng(0)
    cells = np.argwhere(MAZE == FLOOR)
    poses = [(c + rng.uniform(.2, .8), r + rng.uniform(.2, .8), rng.uniform(0, 2 * math.pi))
             for r, c in cells[rng.integers(len(cells), size=500)]]
    env, actions = MazeEnv(), rng.integers(0, 5, size=500).tolist()

    env.reset()

    def game_step(i):
        if env.step(actions[i])[1]:
            env.reset()

    for name, draw in [("render (simple)", lambda i: render(MAZE, *poses[i])),
                       ("render_fast", lambda i: render_fast(MAZE, *poses[i])),
                       ("full game step", game_step)]:
        count, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            draw(count % 500)
            count += 1
        print(f"{name:16s} {count / (time.perf_counter() - start):7.0f} per second")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    if ap.parse_args().speed:
        measure_speed()
    else:
        from tests.poses import POSES
        save_views(POSES)
