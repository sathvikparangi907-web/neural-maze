"""Watch a bot play: python watch_bot.py explorer   (sticky, explorer, spinner or exit)

R: new episode.  Esc: quit.  The white dot on the minimap is the bot's target.
"""
import argparse

import numpy as np
import pygame

from data.bots import BOTS, random_pose
from game.maze_env import MazeEnv
from game.play_real import CELL, MINIMAP, TICKS_PER_SECOND, WINDOW, draw


def main(name, seed=None):
    pygame.init()
    screen = pygame.display.set_mode((WINDOW, WINDOW))
    pygame.display.set_caption(f"Bot: {name}")
    clock, rng, env = pygame.time.Clock(), np.random.default_rng(seed), MazeEnv()
    done = True
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                done = True
        if done:
            frame, done = env.reset(random_pose(env.grid, rng)), False
            bot = BOTS[name](env, rng)
        else:
            frame, done = env.step(bot.act())
        draw(screen, env, frame)
        if getattr(bot, "path", None):
            row, col = bot.path[-1]
            spot = (MINIMAP.x + (col + 0.5) * CELL, MINIMAP.y + (row + 0.5) * CELL)
            pygame.draw.circle(screen, (0, 0, 0), spot, 4)
            pygame.draw.circle(screen, (255, 255, 255), spot, 3)
        pygame.display.flip()
        if done:
            pygame.time.wait(1000)
        clock.tick(TICKS_PER_SECOND)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bot", choices=BOTS)
    main(ap.parse_args().bot)
