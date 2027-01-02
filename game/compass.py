"""The compass strip: the top 4 rows of the picture show which way the player looks.

Four colours go round the horizon: orange east, black south, blue-green west, white north. The
strip shows 144 degrees of it, with the direction straight ahead in the middle, so it always shows
where two colours meet. One turn of 4.5 degrees moves it by exactly 2 pixels.
"""
import numpy as np

ROWS = 4
POSITIONS = 160  # pixels all the way round: 2 per turn
COLOURS = np.array([(255, 130, 0), (0, 0, 0), (0, 220, 220), (255, 255, 255)], dtype=np.uint8)  # E, S, W, N

_round = COLOURS[((np.arange(POSITIONS) + POSITIONS // 8) // (POSITIONS // 4)) % 4]  # each colour is centred on its direction
# STRIPS[p]: the strip when looking in direction p * 2.25 degrees, (160, 4, 64, 3)
STRIPS = np.repeat(_round[(np.arange(POSITIONS)[:, None] + np.arange(64) - 32) % POSITIONS][:, None], ROWS, axis=1)


def position(angle):
    return np.round(np.asarray(angle) * POSITIONS / (2 * np.pi)).astype(int) % POSITIONS


def strip(angle):
    """angle in radians, one or many -> (..., 4, 64, 3)"""
    return STRIPS[position(angle)]


def add_compass(frames, angles):
    """A copy of the frames (..., 64, 64, 3) with the strip for these angles."""
    frames = np.array(frames)
    frames[..., :ROWS, :, :] = strip(angles)
    return frames


def read_compass(frames):
    """(N, 64, 64, 3) -> the direction in degrees that each strip fits best."""
    shown = frames[:, :ROWS].astype(np.float32).mean(1).reshape(len(frames), -1)  # (N, 192)
    known = STRIPS[:, 0].astype(np.float32).reshape(POSITIONS, -1)
    return ((known ** 2).sum(1) - 2 * shown @ known.T).argmin(1) * 360 / POSITIONS
