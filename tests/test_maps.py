import numpy as np
import pytest

from game.maps import EXIT, FLOOR, MAZE, START, parse_map


def open_neighbours(grid, row, col):
    cells = [(row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)]
    return [c for c in cells if grid[c] in (FLOOR, EXIT)]


def test_symbols_become_numbers():
    assert parse_map(["111", "1.2", "1E3", "444"]).tolist() == [
        [1, 1, 1], [1, 0, 2], [1, 9, 3], [4, 4, 4]]


@pytest.mark.parametrize("lines", [
    ["111", "1.1", "11"],   # rows of different length
    ["111", "1x1", "111"],  # unknown symbol
    ["111", "1..", "111"],  # gap in the outer wall: rays would escape
])
def test_broken_maps_are_rejected(lines):
    with pytest.raises(ValueError):
        parse_map(lines)


def test_maze_is_12x12_with_one_exit_and_every_wall_colour_twice():
    assert MAZE.shape == (12, 12)
    assert (MAZE == EXIT).sum() == 1
    for colour in (1, 2, 3, 4):
        assert (MAZE == colour).sum() >= 2


def test_every_floor_cell_and_the_exit_can_be_reached_from_the_start():
    start = (int(START[1]), int(START[0]))
    assert MAZE[start] == FLOOR
    seen, to_visit = {start}, [start]
    while to_visit:
        cell = to_visit.pop()
        if MAZE[cell] == EXIT:  # the episode ends here, so no path goes through it
            continue
        for n in open_neighbours(MAZE, *cell):
            if n not in seen:
                seen.add(n)
                to_visit.append(n)
    assert len(seen) == ((MAZE == FLOOR) | (MAZE == EXIT)).sum()


def test_maze_has_exactly_one_dead_end():
    dead_ends = [tuple(c) for c in np.argwhere(MAZE == FLOOR) if len(open_neighbours(MAZE, *c)) == 1]
    assert len(dead_ends) == 1
