"""Bots that play the maze to create training data. Watch them with watch_bot.py."""
import math
from collections import deque

import numpy as np

from game.maps import EXIT, FLOOR
from game.maze_env import FORWARD, LEFT, RIGHT, TURNS_PER_CIRCLE

RANDOM_SHARE = 0.1               # every bot takes a random action this often
STUCK_STEPS = 30                 # blocked walking steps before a bot picks a new target
AIM_TOLERANCE = math.radians(10)  # turn until the waypoint is this close to straight ahead
ARRIVE_DISTANCE = 0.25           # cells


def pick_cell(grid, rng, visits=None, not_this=None):
    """A random floor cell. With visits (frames per cell), one of the least visited."""
    cells = [c for c in map(tuple, np.argwhere(grid == FLOOR).tolist()) if c != not_this]
    if visits is not None:
        fewest = min(visits[c] for c in cells)
        cells = [c for c in cells if visits[c] == fewest]
    return cells[rng.integers(len(cells))]


def random_pose(grid, rng, visits=None):
    """A random position and angle on the floor, clear of the walls."""
    row, col = pick_cell(grid, rng, visits)
    x, y = col + rng.uniform(0.21, 0.79), row + rng.uniform(0.21, 0.79)
    # float32 is what the recording stores, so a replay can start from exactly this pose.
    return tuple(float(np.float32(v)) for v in (x, y, rng.uniform(0, 2 * math.pi)))


def find_path(grid, start, goal):
    """Shortest list of cells (row, col) from start to goal (BFS), without start itself.

    Never walks through the exit on the way somewhere else: that would end the episode.
    """
    came_from, queue = {start: None}, deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            path = []
            while cell != start:
                path.append(cell)
                cell = came_from[cell]
            return path[::-1]
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = (cell[0] + dr, cell[1] + dc)
            if n not in came_from and (grid[n] == FLOOR or n == goal):
                came_from[n] = cell
                queue.append(n)
    raise ValueError(f"no path from {start} to {goal}")


class Bot:
    def __init__(self, env, rng, visits=None):
        self.env, self.rng, self.visits = env, rng, visits

    def act(self):
        action = self.choose()  # always asked, so the bot's own plan keeps going
        return int(self.rng.integers(5)) if self.rng.random() < RANDOM_SHARE else action


class StickyRandom(Bot):
    """Picks a random action and holds it for 1 to 10 steps."""

    left = 0

    def choose(self):
        if self.left == 0:
            self.action, self.left = int(self.rng.integers(5)), int(self.rng.integers(1, 11))
        self.left -= 1
        return self.action


class Explorer(Bot):
    """Walks to a random floor cell (the least visited, when recording), then picks another."""

    def __init__(self, env, rng, visits=None):
        super().__init__(env, rng, visits)
        self.path, self.blocked, self.walked_from = [], 0, None

    def cell(self):
        return int(self.env.y), int(self.env.x)

    def new_path(self, stuck):
        goal = pick_cell(self.env.grid, self.rng, self.visits, not_this=self.cell())
        return find_path(self.env.grid, self.cell(), goal)

    def arrived(self):
        """Called at the end of a path."""

    def choose(self):
        if self.walked_from == (self.env.x, self.env.y):
            self.blocked += 1  # it wanted to walk but did not move
        self.walked_from = None
        stuck = self.blocked >= STUCK_STEPS
        if stuck or not self.path:
            self.path, self.blocked = self.new_path(stuck), 0

        row, col = self.path[0]
        dx, dy = col + 0.5 - self.env.x, row + 0.5 - self.env.y
        if math.hypot(dx, dy) < ARRIVE_DISTANCE:
            self.path.pop(0)
            self.blocked = 0
            if not self.path:
                self.arrived()
            return self.choose()
        error = (math.atan2(dy, dx) - self.env.angle + math.pi) % (2 * math.pi) - math.pi
        if abs(error) > AIM_TOLERANCE:
            return RIGHT if error > 0 else LEFT
        self.walked_from = (self.env.x, self.env.y)
        return FORWARD


class Spinner(Explorer):
    """Like the explorer, but turns one full circle whenever it arrives."""

    spins_left = 0

    def arrived(self):
        self.spins_left = TURNS_PER_CIRCLE
        self.direction = LEFT if self.rng.random() < 0.5 else RIGHT

    def choose(self):
        if self.spins_left > 0:
            self.spins_left -= 1
            return self.direction
        return super().choose()


class ExitSeeker(Explorer):
    """Walks to the exit. If stuck, it goes somewhere random first."""

    def new_path(self, stuck):
        if stuck:
            return super().new_path(stuck)
        goal = tuple(np.argwhere(self.env.grid == EXIT)[0].tolist())
        return find_path(self.env.grid, self.cell(), goal)


BOTS = {"sticky": StickyRandom, "explorer": Explorer, "spinner": Spinner, "exit": ExitSeeker}
