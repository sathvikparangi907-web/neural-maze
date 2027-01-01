"""Why does the model get lost: could its 4 past frames have been from many places?

    python -m eval.ambiguity checkpoints/edm_noise/last.pt:0.1

Lost = the first of at least 5 frames in a row in the wrong place. The past frames are ambiguous
if, with the keys pressed between them, they fit a place more than 0.5 cells or 15 degrees from
the truth as well as they fit the best place.

Two checks: were they ambiguous more often just before getting lost than earlier in the same
episode, and does the model get lost more often after a fresh start from ambiguous real frames,
where no errors have added up yet?
"""
import argparse
import math

import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.metrics import LOST_WITHIN as FRAMES, first_lost, load_episodes, load_for_play, to_model
from eval.views import DIRECTIONS, NEAR_CELLS, NEAR_DEGREES, SPACING, TIE, ViewLibrary, right_place
from game.maps import EXIT, FLOOR, MAZE
from game.maze_env import BACK, FORWARD, LEFT, MARGIN, RIGHT, STEP_SIZE, TURN_DEGREES
from model.dataset import CONTEXT
from sample import rollout

PAST = 64  # the longest memory of any model, in steps
RESTART_EVERY, RESTART_CHECKS = 10, (1, 5, 10, 20)  # fresh starts, and the frames where they are scored


class Places:
    """Every pose of the view library, and which of them fit a few frames in a row."""

    def __init__(self, library):
        self.library, self.device = library, library.device
        self.x, self.y = library.xy.T
        self.angle = torch.deg2rad(library.degrees)
        self.point_at = torch.full((MAZE.shape[0] * 10, MAZE.shape[1] * 10), -1, device=self.device)
        first = slice(None, None, DIRECTIONS)  # one entry per position
        self.point_at[self.grid(self.y[first]), self.grid(self.x[first])] = torch.arange(len(self.x[first]), device=self.device)

    @staticmethod
    def grid(v):
        return ((v - 1) / SPACING + 1e-4).floor().long()

    @staticmethod
    def move(x, y, angle, action):
        """One step of the game for many players at once. action: one for all, or a tensor with one each."""
        if isinstance(action, torch.Tensor):
            angle = angle + math.radians(TURN_DEGREES) * ((action == RIGHT).int() - (action == LEFT).int())
            size = STEP_SIZE * ((action == FORWARD).int() - (action == BACK).int())
        elif action in (LEFT, RIGHT):
            return x, y, angle + math.radians(TURN_DEGREES) * (1 if action == RIGHT else -1)
        elif action in (FORWARD, BACK):
            size = STEP_SIZE if action == FORWARD else -STEP_SIZE
        else:
            return x, y, angle
        solid = torch.as_tensor(~np.isin(MAZE, (FLOOR, EXIT)), device=x.device)
        hits = lambda x, y: torch.stack([solid[(y + dy).long(), (x + dx).long()]
                                         for dx in (-MARGIN, MARGIN) for dy in (-MARGIN, MARGIN)]).any(0)
        new_x, new_y = x + size * angle.cos(), y + size * angle.sin()
        x = torch.where(hits(new_x, y), x, new_x)
        return x, torch.where(hits(x, new_y), y, new_y), angle

    def distances(self, frames):
        """(frames, poses): how different every frame is from every view."""
        return torch.cat([d for _, d in self.library.distances(frames)], 1)

    def ambiguous(self, distances, actions, truth, tie=TIE):
        """distances of some frames in a row, the actions between them, the true last pose.

        Every pose is tried as the start and moved along with the actions.
        Returns (fits a wrong place too?, number of maze cells it fits).
        """
        x, y, angle, total = self.x, self.y, self.angle, distances[0].clone()
        for d, action in zip(distances[1:], actions):
            x, y, angle = self.move(x, y, angle, action)
            point = self.point_at[self.grid(y), self.grid(x)]
            turn = torch.rad2deg(angle) / (360 / DIRECTIONS)  # 4.5 degrees falls between two views: take the better one
            both = [d[(point * DIRECTIONS + t.long() % DIRECTIONS).clamp(min=0)] for t in ((turn + 1e-3).floor(), (turn - 1e-3).ceil())]
            total += torch.minimum(*both).masked_fill(point < 0, math.inf)
        fits = total / len(distances) <= total.min() / len(distances) + tie
        turned = lambda to: ((torch.rad2deg(angle - to) + 180) % 360 - 180).abs()
        off = lambda x0, y0, angle0: torch.maximum(torch.hypot(x - x0, y - y0) / NEAR_CELLS, turned(angle0) / NEAR_DEGREES)
        # Measured from the best fit nearest to the truth, not from the truth itself: a model that is
        # already a little off would otherwise look ambiguous just for being near the limit.
        here = off(*truth).masked_fill(~fits, math.inf).argmin()
        wrong = off(x[here], y[here], angle[here]) > 1
        cells = torch.unique(y[fits].long() * 100 + x[fits].long())
        return bool((fits & wrong).any()), len(cells)


def with_past(frames, actions, e, t, steps):
    """Fresh starts from the 4 real frames t .. t+3 of episodes e, with the real past before them.

    Returns the last 65 real frames, and the 64 actions between them plus the next `steps`.
    Before the start of an episode its first frame is repeated, with action "none", as in training.
    """
    now = (t + CONTEXT - 1)[:, None]
    j = now + np.arange(-PAST, steps)
    return frames[e[:, None], np.maximum(j[:, : PAST + 1], 0)], np.where(j >= 0, actions[e[:, None], np.maximum(j, 0)], 0)


@torch.no_grad()
def play(model, frames, actions, seed=0):
    """Start from these real frames and the actions between them, then play the rest of the actions.

    Returns the frames the model makes, uint8 (B, steps, 64, 64, 3).
    """
    torch.manual_seed(seed)
    context = torch.cat([to_model(frames[:, i], "cuda") for i in range(frames.shape[1])], 1)
    keys, given = torch.from_numpy(actions.astype(np.int64)).cuda(), frames.shape[1] - 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        made = [((f.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for f in rollout(model, context, keys[:, :given], keys[:, given:])]
    return np.stack(made, 1)


def start_points(episodes):
    """Every 10th frame of the first 200, in every episode: (episode, frame)."""
    return tuple(a.ravel() for a in np.meshgrid(np.arange(episodes), np.arange(0, FRAMES, RESTART_EVERY), indexing="ij"))


def fresh_starts(model, real, actions):
    """Restart the model from real frames; returns its frames after 1, 5, 10 and 20 steps, (points, 4, ...)."""
    e, t = start_points(len(real))
    return np.concatenate([play(model, *with_past(real, actions, e[part], t[part], max(RESTART_CHECKS)))
                           [:, np.array(RESTART_CHECKS) - 1] for part in np.array_split(np.arange(len(e)), 8)])


def really_ambiguous(places, real, actions, states):
    """[i, k]: do the 4 real frames k .. k+3 of episode i fit more than one place?"""
    out = np.zeros((len(real), FRAMES), dtype=bool)
    for i in range(len(real)):
        d = places.distances(real[i, : FRAMES + CONTEXT - 1])
        for k in range(FRAMES):
            out[i, k] = places.ambiguous(d[k : k + CONTEXT], actions[i, k : k + CONTEXT - 1], states[i, k + CONTEXT - 1])[0]
    return out


def group_difference(change, episode, group, other=None, seed=0):
    """Mean change in a group of starts (minus that in another group), with a 95% interval.

    Whole episodes are drawn again, because starts from one episode are alike.
    """
    draw = np.random.default_rng(seed).integers(episode.max() + 1, size=(10_000, episode.max() + 1))

    def means(part):
        total, count = np.bincount(episode, change * part), np.bincount(episode, part)
        return np.append(total.sum() / count.sum(), total[draw].sum(1) / count[draw].sum(1))

    x = means(group) - (0 if other is None else means(other))
    return x[0], *np.quantile(x[1:], [0.025, 0.975])


def interval(values, seed=0):
    values = np.asarray(values, dtype=float)
    again = values[np.random.default_rng(seed).integers(len(values), size=(10_000, len(values)))].mean(1)
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*100 * np.array([values.mean(), *np.quantile(again, [0.025, 0.975])]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="checkpoint or checkpoint:context_noise_level")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    model = load_for_play(args.model, args.steps)
    real, actions, states = load_episodes(DRIFT_SET)
    episodes = np.arange(len(real))
    played = np.concatenate([real[:, :CONTEXT], play(model, real[:, :CONTEXT], actions[:, : CONTEXT - 1 + FRAMES])], 1)
    (e, t), fresh = start_points(len(real)), fresh_starts(model, real, actions)
    del model
    torch.cuda.empty_cache()

    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()  # everything else is done, so there is room
    places = Places(library)
    in_place = lambda frames, truth: right_place(*library.match(frames, truth)[:, 1:].T)
    lost = first_lost(np.stack([in_place(p[CONTEXT:], s[CONTEXT : CONTEXT + FRAMES]) for p, s in zip(played, states)]))
    print(f"lost within {FRAMES} frames: {(lost >= 0).sum()} of {len(episodes)}, median frame {np.median(lost[lost >= 0]) + 1:.0f}")

    # [i, k]: were the 4 frames before generated frame k ambiguous, as the model saw them / in reality?
    seen, truly = np.zeros((len(episodes), FRAMES), dtype=bool), really_ambiguous(places, real, actions, states)
    for i in episodes:
        n = lost[i] + 1 if lost[i] >= 0 else FRAMES
        d = places.distances(played[i, : n + CONTEXT - 1])
        for k in range(n):
            seen[i, k] = places.ambiguous(d[k : k + CONTEXT], actions[i, k : k + CONTEXT - 1], states[i, k + CONTEXT - 1])[0]

    who = np.flatnonzero(lost > 0)
    print(f"\n{'4 past frames ambiguous (%)':30s}{'before loss':>12s}{'earlier':>9s}   difference (95% interval)")
    for name, x in (("as the model saw them", seen), ("the real frames", truly)):
        at, before = np.array([x[i, lost[i]] for i in who]), np.array([x[i, : lost[i]].mean() for i in who])
        print(f"{name:30s}{100 * at.mean():12.0f}{100 * before.mean():9.0f}   {interval(at - before)}")
    print(f"real frames in general: {100 * truly.mean():.0f}%")

    wrong = ~np.stack([in_place(fresh[:, j], states[e, t + CONTEXT - 1 + h]) for j, h in enumerate(RESTART_CHECKS)], 1)
    unclear = truly[e, t]
    print(f"\nfresh starts in the wrong place (%), {unclear.sum()} ambiguous and {(~unclear).sum()} clear")
    for j, h in enumerate(RESTART_CHECKS):
        print(f"after {h:2d} frames: ambiguous {100 * wrong[unclear, j].mean():5.1f}   clear {100 * wrong[~unclear, j].mean():5.1f}")

    # Longer memory can only help if something clear was in view during the last 64 frames.
    losses = np.flatnonzero(lost >= 0)
    unclear = np.array([truly[i, lost[i]] for i in losses])
    remembered = np.array([(~truly[i, max(0, lost[i] - 61) : lost[i] + 1]).any() for i in losses])
    print(f"\nreal frames before the {len(losses)} losses: clear {(~unclear).sum()}, ambiguous but clear earlier "
          f"{(unclear & remembered).sum()}, never clear {(unclear & ~remembered).sum()}")
