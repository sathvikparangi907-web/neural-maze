"""Play the neural network: python play_neural.py

Left: the real game. Right: the AI game, with the same keys. The AI starts from 4 real frames;
after that it only sees its own pictures and your keys.

W/S or up/down: walk.  A/D or left/right: turn.  R: restart both.  T: fresh real frames for the AI.
Esc: quit.  --ai-only: just the AI game; no game code runs while you play.
"""
import argparse
import time
from collections import deque

import numpy as np
import pygame
import torch

from eval.views import standing_points
from game.compass import ROWS, add_compass
from game.maps import COLOURS, EXIT, MAZE
from game.maze_env import NONE, MazeEnv, render_fast
from game.play_real import TICKS_PER_SECOND, WINDOW, choose_action, read_keys
from game.play_real import draw as draw_real
from model.dataset import CONTEXT
from sample import History

MODELS = {"noise": ("context noise", "checkpoints/edm_noise/last.pt"),
          "model1": ("Model 1: 8 frames", "checkpoints/memory_frames/last.pt"),
          "model2": ("Model 2: 8 frames + keys", "checkpoints/memory_actions/last.pt"),
          "compass": ("compass strip", "checkpoints/compass/last.pt")}
GAP, BAR = 8, 56  # pixels between the two games, and for the text below them
PAST = 64         # the longest memory of any model, in steps


def looks_like_exit(frame):
    """Is at least 95% of the picture, without the rows of the compass, the pink of the exit?"""
    return (np.abs(frame[ROWS:].astype(int) - COLOURS[EXIT]).max(-1) <= 15).mean() >= 0.95


class RealGame:
    """The real maze, with its last frames and keys: what the AI gets when you press T."""

    def __init__(self, compass=False):
        self.env = MazeEnv(compass=compass)
        self.restart()

    def restart(self):
        self.frames, self.keys = deque([self.env.reset()], maxlen=PAST + 1), deque(maxlen=PAST)
        for _ in range(CONTEXT - 1):  # stand still until there are 4 frames
            self.step(NONE)

    def step(self, action):
        self.frames.append(self.env.step(action)[0])
        self.keys.append(action)


class AIGame:
    """The model playing on its own pictures. It never gets a position, only pictures and keys."""

    def __init__(self, model, device="cuda"):
        self.model, self.device = model, device

    def start(self, frames, keys):
        """Real frames, and the keys pressed between them."""
        context = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1
        self.history = History(self.model, context.flatten(0, 1)[None], torch.tensor([list(keys)], device=self.device))
        self.frame, self.at_exit = frames[-1], False

    @torch.no_grad()
    def step(self, action):
        if self.at_exit:  # stay on the last picture until R or T
            return
        action = torch.tensor([action], device=self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16):
            frame = self.model.predict(*self.history.inputs(action))
        self.history.add(frame, action)
        self.frame = ((frame[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        self.at_exit = looks_like_exit(self.frame)


def random_start(rng, compass=False):
    """4 real frames of standing still somewhere in the maze."""
    points = [(x, y) for x, y in standing_points() if MAZE[int(y), int(x)] != EXIT]
    point, angle = points[rng.integers(len(points))], rng.uniform(0, 2 * np.pi)
    frame = render_fast(MAZE, *point, angle)
    frame = add_compass(frame, angle) if compass else frame
    return [frame] * CONTEXT, [NONE] * (CONTEXT - 1)


def window_size(ai_only):
    return (WINDOW if ai_only else 2 * WINDOW + GAP), WINDOW + BAR


def draw(screen, game, ai, name, fps, milliseconds):
    """The real game (unless game is None), the AI's picture, the messages and the speed."""
    font, small = pygame.font.Font(None, 48), pygame.font.Font(None, 24)
    screen.fill((25, 25, 25))
    left = 0
    if game:
        draw_real(screen, game.env, game.frames[-1])
        screen.blit(small.render("Real game", True, (255, 255, 255)), (8, WINDOW + 8))
        left = WINDOW + GAP
    picture = pygame.surfarray.make_surface(ai.frame.swapaxes(0, 1))
    screen.blit(pygame.transform.scale(picture, (WINDOW, WINDOW)), (left, 0))
    screen.blit(small.render(f"AI game ({name})", True, (255, 255, 255)), (left + 8, WINDOW + 8))
    speed = small.render(f"{fps:.0f} steps/s, AI {milliseconds:.0f} ms", True, (255, 255, 255))
    screen.blit(speed, (left + WINDOW - speed.get_width() - 8, WINDOW + 8))
    screen.blit(small.render("WASD/arrows: move   R: restart   T: fresh real frames", True, (170, 170, 170)), (8, WINDOW + 32))
    for x, at_exit in ((0, game and game.env.at_exit), (left, ai.at_exit)):
        if at_exit:
            text = font.render("You reached the exit", True, (255, 255, 255), (0, 0, 0))
            screen.blit(text, text.get_rect(center=(x + WINDOW // 2, WINDOW // 2)))


def play(model, name, ai_only=False, device="cuda"):
    pygame.init()
    screen = pygame.display.set_mode(window_size(ai_only))
    pygame.display.set_caption("Neural Maze")
    clock, rng = pygame.time.Clock(), np.random.default_rng()
    compass = getattr(model, "compass", False)  # the AI gets a real strip only in its start frames (and after R or T)
    game, ai = None if ai_only else RealGame(compass), AIGame(model, device)
    first = random_start(rng, compass) if ai_only else (game.frames, game.keys)
    ai.start(*first)
    held, milliseconds = set(), 0.0
    while (tapped := read_keys(held)) is not None:
        restart = pygame.K_r in tapped
        if restart or pygame.K_t in tapped:
            if game and (restart or game.env.at_exit):  # nothing to continue from at the exit
                game.restart()
            ai.start(*((game.frames, game.keys) if game else random_start(rng, compass)))
        else:
            action = choose_action(held | tapped)
            if game and not game.env.at_exit:
                game.step(action)
            begin = time.perf_counter()
            ai.step(action)
            milliseconds += 0.1 * (1000 * (time.perf_counter() - begin) - milliseconds)
        draw(screen, game, ai, name, clock.get_fps(), milliseconds)
        pygame.display.flip()
        clock.tick(TICKS_PER_SECOND)
    pygame.quit()


if __name__ == "__main__":
    from eval.metrics import load_for_play

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, default="noise")
    ap.add_argument("--ai-only", action="store_true", help="show only the AI game")
    args = ap.parse_args()
    name, path = MODELS[args.model]
    print(f"starting {name} (about half a minute)", flush=True)
    model = load_for_play(f"{path}:0.1", steps=3, compass=True)
    model.unet.compile(mode="reduce-overhead")  # without it the game misses 20 steps per second
    warm = AIGame(model)
    warm.start(*random_start(np.random.default_rng(0), model.compass))
    for _ in range(20):  # the first pictures are slow: the model is compiled then
        warm.step(NONE)
    play(model, name, args.ai_only)
