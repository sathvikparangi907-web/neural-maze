import math

import numpy as np
import pytest

from game.maps import EXIT, FLOOR, MAZE, parse_map
from game.maze_env import CEILING, COLOURS, FLOOR_COLOUR, SIZE, cast_ray, render
from tests.poses import POSES

ROOM = parse_map(["11111", "1...2", "1...2", "1...2", "33333"])
HALL = parse_map(["1111111111", "1........2", "1111111111"])


def wall_heights(frame):
    is_wall = (frame != CEILING).any(axis=2) & (frame != FLOOR_COLOUR).any(axis=2)
    return is_wall.sum(axis=0)


# --- ray distances ---

@pytest.mark.parametrize("degrees, distance, wall, side", [
    (0, 2.5, 2, "EW"), (90, 1.5, 3, "NS"), (180, 0.5, 1, "EW"), (270, 1.5, 1, "NS")])
def test_straight_rays(degrees, distance, wall, side):
    hit = cast_ray(ROOM, 1.5, 2.5, math.radians(degrees))
    assert hit == (pytest.approx(distance), wall, side)


def test_the_slanted_ray_from_the_worked_example():
    angle = math.atan2(1, 2)  # 1 down for every 2 across
    distance, wall, side = cast_ray(ROOM, 1.5, 2.5, angle)
    assert distance == pytest.approx(math.hypot(2.5, 1.25))  # hits x=4, y=3.75
    assert distance * math.cos(angle) == pytest.approx(2.5)
    assert (wall, side) == (2, "EW")


def test_dda_agrees_with_creeping_along_the_ray():
    rng = np.random.default_rng(0)
    cells = np.argwhere(MAZE == FLOOR)
    for _ in range(100):
        row, col = cells[rng.integers(len(cells))]
        x, y, angle = col + rng.uniform(.2, .8), row + rng.uniform(.2, .8), rng.uniform(0, 2 * math.pi)
        distance, _, _ = cast_ray(MAZE, x, y, angle)
        d = np.arange(0, 17, 0.001)
        hits = MAZE[(y + d * math.sin(angle)).astype(int).clip(0, 11),
                    (x + d * math.cos(angle)).astype(int).clip(0, 11)] != FLOOR
        crept = d[hits.argmax()]
        # Creeping can step over a wall corner, so it may only ever report too far.
        assert distance <= crept + 1e-9
        assert MAZE[int(y + (distance + 1e-6) * math.sin(angle)),
                    int(x + (distance + 1e-6) * math.cos(angle))] != FLOOR


# --- frames ---

def test_frame_is_64x64_rgb_bytes():
    frame = render(ROOM, 2.5, 2.5, 0.3)
    assert frame.shape == (SIZE, SIZE, 3) and frame.dtype == np.uint8


def test_flat_wall_has_the_same_height_in_every_column():
    heights = wall_heights(render(ROOM, 1.7, 2.5, 0))  # wall 2.3 cells ahead
    assert set(heights[20:44]) == {int(64 / 2.3)}


def test_side_wall_edges_are_straight_lines():
    heights = wall_heights(render(HALL, 1.3, 1.5, 0))[8:28]  # columns 0-7 are taller than the screen
    columns = np.arange(len(heights))
    line = np.polyval(np.polyfit(columns, heights, 1), columns)
    assert np.abs(heights - line).max() < 1  # only rounding to whole pixels


def test_a_wall_right_in_front_fills_the_screen():
    frame = render(ROOM, 3.7, 2.5, 0)
    assert (wall_heights(frame)[16:48] == SIZE).all()


def test_shading_by_distance_and_by_side():
    shade = 1 / (1 + 0.15 * 2)
    east = render(ROOM, 2.0, 2.5, 0)[32, 32]
    south = render(ROOM, 2.5, 2.0, math.pi / 2)[32, 32]
    assert np.abs(east - np.array(COLOURS[2]) * shade).max() <= 1
    assert np.abs(south - np.array(COLOURS[3]) * shade * 0.7).max() <= 1


def test_right_side_of_the_screen_is_the_players_right():
    frame = render(ROOM, 1.3, 2.5, 0)  # facing east, so south (blue, 3) is on the right
    assert frame[32, 63].argmax() == np.argmax(COLOURS[3])
    assert frame[32, 0].argmax() == np.argmax(COLOURS[1])


def test_check_poses_stand_on_floor():
    assert all(MAZE[int(y), int(x)] == FLOOR for x, y, _ in POSES.values())


def test_exit_is_visible_from_pose_d():
    x, y, degrees = POSES["D"]
    assert cast_ray(MAZE, x, y, math.radians(degrees))[1] == EXIT
