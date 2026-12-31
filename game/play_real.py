"""Play the real maze: python -m game.play_real

W/S or up/down: walk.  A/D or left/right: turn.  R: restart.  Esc: quit.
"""
import math

import pygame

from game.maps import COLOURS, EXIT
from game.maze_env import BACK, FORWARD, LEFT, NONE, RIGHT, SIZE, MazeEnv

WINDOW, TICKS_PER_SECOND = 512, 20
CELL = 9  # minimap pixels per maze cell
MINIMAP = pygame.Rect(WINDOW - 12 * CELL - 8, 8, 12 * CELL, 12 * CELL)

# The game takes one action per step. If you hold walk and turn together, turning wins.
KEYS = [(LEFT, {pygame.K_a, pygame.K_LEFT}), (RIGHT, {pygame.K_d, pygame.K_RIGHT}),
        (FORWARD, {pygame.K_w, pygame.K_UP}), (BACK, {pygame.K_s, pygame.K_DOWN})]


def choose_action(keys):
    for action, options in KEYS:
        if keys & options:
            return action
    return NONE


def read_keys(held):
    """Update the set of held keys. Returns the keys pressed since last time, or None to quit."""
    tapped = set()  # so a quick tap between two steps still counts
    for event in pygame.event.get():
        if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return None
        if event.type == pygame.KEYDOWN:
            held.add(event.key)
            tapped.add(event.key)
        elif event.type == pygame.KEYUP:
            held.discard(event.key)
        elif event.type == pygame.WINDOWFOCUSLOST:
            held.clear()  # key releases are not reported to a window without focus
    return tapped


def draw(screen, env, frame):
    """Show the 64x64 frame scaled up, then the minimap on top (window only)."""
    picture = pygame.surfarray.make_surface(frame.swapaxes(0, 1))  # a copy; frame is not touched
    screen.blit(pygame.transform.scale(picture, (WINDOW, WINDOW)), (0, 0))
    pygame.draw.rect(screen, (235, 235, 235), MINIMAP)
    for (row, col), wall in ((c, env.grid[c]) for c in zip(*env.grid.nonzero())):
        pygame.draw.rect(screen, COLOURS[int(wall)],
                         (MINIMAP.x + col * CELL, MINIMAP.y + row * CELL, CELL, CELL))
    x, y = MINIMAP.x + env.x * CELL, MINIMAP.y + env.y * CELL
    pygame.draw.line(screen, (0, 0, 0), (x, y),
                     (x + 8 * math.cos(env.angle), y + 8 * math.sin(env.angle)), 2)
    pygame.draw.circle(screen, (0, 0, 0), (x, y), 3)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW, WINDOW))
    pygame.display.set_caption("Neural Maze (real game) - find the pink exit")
    font = pygame.font.Font(None, 48)
    clock = pygame.time.Clock()
    env = MazeEnv()
    frame = env.reset()
    held = set()
    while (tapped := read_keys(held)) is not None:
        if pygame.K_r in tapped:
            frame, done = env.reset(), False
        else:
            frame, done = env.step(choose_action(held | tapped))
        draw(screen, env, frame)
        if done:
            message = f"Exit found in {env.steps} steps!" if env.at_exit else "Time's up!"
            text = font.render(message, True, (255, 255, 255), (0, 0, 0))
            screen.blit(text, text.get_rect(center=(WINDOW // 2, WINDOW // 2)))
            pygame.display.flip()
            pygame.time.wait(1500)
            frame = env.reset()
        pygame.display.flip()
        clock.tick(TICKS_PER_SECOND)
    pygame.quit()


if __name__ == "__main__":
    main()
