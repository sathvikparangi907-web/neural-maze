"""Does the AI game obey the rules of the maze? Five tests, from 20 start positions
(circle and u-turn: 100).

    python -m eval.logic_tests "context noise=checkpoints/edm_noise/last.pt:0.1" ...

circle: two full circles.      u-turn: walk away, turn round, walk back, turn round; 5 times (30 s).
wall:   walk into a wall, keep pushing for 30 steps, then walk back 10.
colour: look at a wall, turn 90 degrees away and back.       exit: walk into the exit.

The keys are fixed in advance and the same for every model, which starts from 4 real frames.
With two or more models, the difference (last minus the one before) is shown with its 95% range over the starts.
For circle and u-turn the second round is scored twice: against the real game, and against the
AI's own pictures of the first round. The starts were chosen without looking at any model.
"""
import argparse
import math
import zlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from eval.ambiguity import Places, play
from eval.metrics import difference, load_for_play, start_frames
from eval.smooth import SMOOTH, smooth
from eval.views import NEAR_CELLS, NEAR_DEGREES, VALID, ViewLibrary, right_place, standing_points
from game.maps import COLOURS, EXIT, MAZE
from game.maze_env import BACK, FORWARD, LEFT, NONE, RIGHT, TURNS_PER_CIRCLE, MazeEnv
from model.dataset import CONTEXT
from play_neural import looks_like_exit

STARTS, MORE_STARTS = 20, 100    # more for circle and u-turn, where nearly every start fails
LAP, HALF, QUARTER = TURNS_PER_CIRCLE, TURNS_PER_CIRCLE // 2, TURNS_PER_CIRCLE // 4
WALK = 20                       # steps: 2.4 cells
LOOP = 2 * (WALK + HALF)        # there and back again, facing the same way as at the start
EVERY = 5                       # circle and u-turn: only every 5th picture is kept and scored
LATE = 5                        # steps the exit may come too early or too late
SECOND = 20                     # steps in one second


class Case(NamedTuple):
    poses: list
    keys: np.ndarray            # (starts, steps)
    frames: np.ndarray          # of the real game: (starts, kept steps + 1, 64, 64, 3), the first one included
    states: np.ndarray          # its x, y, angle
    when: np.ndarray            # the step where the wall or the exit is reached
    every: int                  # which steps are kept


def watch(pose, keys):
    env = MazeEnv()
    frames, states = [env.reset(pose)], [(env.x, env.y, env.angle)]
    for key in keys:
        frames.append(env.step(int(key))[0])
        states.append((env.x, env.y, env.angle))
    return np.stack(frames), np.array(states)


def build(rng, angle, script, starts=STARTS, every=1):
    """Try random positions until enough fit. script(pose, i) returns the keys and `when`, or None if it does not fit."""
    points = [p for p in standing_points() if MAZE[int(p[1]), int(p[0])] != EXIT]
    poses, keys, when = [], [], []
    for k in rng.permutation(len(points)):
        pose = (*points[k], angle(rng, *points[k]))
        if (found := script(pose, len(poses))) is not None:
            poses.append(pose)
            keys.append(found[0])
            when.append(found[1])
        if len(poses) == starts:
            break
    longest = max(map(len, keys))
    keys = np.array([k + [NONE] * (longest - len(k)) for k in keys])
    frames, states = zip(*([x[::every] for x in watch(p, k)] for p, k in zip(poses, keys)))
    return Case(poses, keys, np.stack(frames), np.stack(states), np.array(when), every)


any_angle = lambda rng, x, y: rng.uniform(0, 2 * math.pi)
along_grid = lambda rng, x, y: rng.integers(4) * math.pi / 2  # straight at a wall, so there is no sliding
side = lambda i: (LEFT, RIGHT)[i % 2]


def steps_until(pose, happened, most=25):
    """Walk forward: the step after which happened(env, moved) is true, or None."""
    env = MazeEnv()
    env.reset(pose)
    for n in range(most + 1):
        before = env.x, env.y
        env.step(FORWARD)
        if happened(env, abs(env.x - before[0]) + abs(env.y - before[1]) > 1e-9):
            return n
    return None


def near_exit(frames):
    return any(looks_like_exit(f) for f in frames)  # in front of it the view is pink too


def circle(rng):
    def script(pose, i):
        return None if near_exit(watch(pose, [RIGHT] * LAP)[0]) else ([side(i)] * 2 * LAP, 0)
    return build(rng, any_angle, script, MORE_STARTS, EVERY)


def u_turn(rng):
    def script(pose, i):
        states = watch(pose, [FORWARD] * WALK)[1]
        if np.linalg.norm(states[-1, :2] - states[0, :2]) < WALK * 0.12 - 1e-6:
            return None  # touched a wall
        turn = [side(i)] * HALF
        loop = [FORWARD] * WALK + turn + [FORWARD] * WALK + turn
        frames, states = watch(pose, loop)
        if near_exit(frames) or not np.allclose(states[-1, :2], states[0, :2]):
            return None  # rounding can make it touch a wall on the way back only
        return loop * (30 * SECOND // LOOP), 0
    return build(rng, any_angle, script, MORE_STARTS, EVERY)


def wall(rng):
    def script(pose, i):
        n = steps_until(pose, lambda env, moved: not moved)
        reaches_exit = steps_until(pose, lambda env, moved: env.at_exit) is not None
        return None if n is None or n < 10 or reaches_exit else ([FORWARD] * (n + 30) + [BACK] * 10, n)
    return build(rng, along_grid, script)


def colour(rng):
    count = dict.fromkeys((1, 2, 3, 4), 0)

    def script(pose, i):
        keys = [NONE] * 20 + [side(i)] * QUARTER + [LEFT + RIGHT - side(i)] * QUARTER
        found = centre_colour(MazeEnv().reset(pose))
        near = steps_until(pose, lambda env, moved: not moved)
        if near is None or near < 5 or count.get(found, STARTS) >= STARTS // 4:
            return None
        count[found] += 1
        return keys, 0
    return build(rng, along_grid, script)


def exit_walk(rng):
    row, col = np.argwhere(MAZE == EXIT)[0] + 0.5
    aim = lambda rng, x, y: math.atan2(row - y, col - x) + math.radians(rng.uniform(-3, 3))

    def script(pose, i):
        n = steps_until(pose, lambda env, moved: env.at_exit, most=40)
        return None if n is None or n < 14 else ([FORWARD] * (n + 1 + 2 * SECOND), n + 1)
    case = build(rng, aim, script)
    # Right in front of the exit the view is already pink, so "when" is the first pink picture, not the step inside.
    return case._replace(when=np.array([exit_step(f[1:]) for f in case.frames]))


TESTS = {"circle": circle, "u-turn": u_turn, "wall": wall, "colour": colour, "exit": exit_walk}


def centre_colour(frame):
    """The wall type (1-4, 9 for the exit) in the middle of the picture, or 0 if it is no wall colour."""
    middle = frame[30:34, 28:36].reshape(-1, 3).astype(float).mean(0)
    types = np.array(list(COLOURS))
    walls = np.array(list(COLOURS.values()), dtype=float)
    alike = walls @ middle / np.linalg.norm(walls, axis=1) / max(np.linalg.norm(middle), 1e-9)  # brightness does not matter
    return int(types[alike.argmax()]) if alike.max() > 0.98 else 0


def exit_step(frames):
    """The number (from 1) of the first fully pink picture, or None."""
    return next((i for i, f in enumerate(frames, 1) if looks_like_exit(f)), None)


def broken_stretch(ok):
    """Per row, the longest run of pictures in a row that are not ok."""
    longest = run = np.zeros(len(ok), dtype=int)
    for column in ok.T:
        run = np.where(column, 0, run + 1)
        longest = np.maximum(longest, run)
    return longest


def same_place(places, a, b):
    """For each pair: are both valid views, and is there one place (within 0.5 cells, 15 degrees) that fits both?"""
    pairs = np.stack([a, b], 1).reshape(-1, *a.shape[1:])
    return smooth(places, pairs, np.zeros((len(pairs) - 1) * 10, dtype=int), NEAR_CELLS, NEAR_DEGREES)[::2] == SMOOTH


def score(places, cases, shown):
    """shown[test]: the pictures after each kept step, (starts, steps, 64, 64, 3). Returns {name: one number per start}."""
    def look(frames, states):
        """(starts, n, ...) -> right place and valid view, (starts, n)"""
        flat, truth = frames.reshape(-1, 64, 64, 3), states.reshape(-1, 3)
        got = np.concatenate([places.library.match(flat[i : i + 400], truth[i : i + 400]) for i in range(0, len(flat), 400)])
        d, cells, degrees = got.reshape(*frames.shape[:2], 3).transpose(2, 0, 1)
        return right_place(cells, degrees), d <= VALID

    out = {}
    for test, lap in (("circle", LAP), ("u-turn", LOOP)):
        if test not in cases:
            continue
        frames, n = shown[test], lap // EVERY  # n pictures in each round
        right, valid = look(frames, cases[test].states[:, 1:])
        out[f"{test}: back at the start after 1 round"] = right[:, n - 1]
        if test == "u-turn":
            out["u-turn: turned round"], out["u-turn: walked back"] = right[:, (WALK + HALF) // EVERY - 1], right[:, (2 * WALK + HALF) // EVERY - 1]
            out["30 s: valid pictures"] = valid.mean(1)
            out["30 s: valid pictures in the last 5 s"] = valid[:, -5 * SECOND // EVERY :].mean(1)
            out["30 s: never broken for 1 s"] = broken_stretch(valid) < SECOND // EVERY
            out["30 s: right place"] = right.mean(1)
        out[f"{test}: round 1 like the real game"] = right[:, :n].mean(1)
        out[f"{test}: round 2 like the real game"] = right[:, n : 2 * n].mean(1)
        first, second = (frames[:, a : a + n].reshape(-1, 64, 64, 3) for a in (0, n))
        same = [same_place(places, first[i : i + 48], second[i : i + 48]) for i in range(0, len(first), 48)]
        out[f"{test}: round 2 like its own round 1"] = np.concatenate(same).reshape(len(frames), n).mean(1)

    if "wall" in cases:
        case, frames, rows = cases["wall"], shown["wall"], np.arange(STARTS)
        moments = np.stack([case.when, case.when + 30, case.when + 40], 1)
        right, _ = look(frames[rows[:, None], moments - 1], case.states[rows[:, None], moments])
        out["wall: stops at the wall"], out["wall: still there after 30 more steps"], out["wall: right after walking back"] = right.T
        out["wall: own picture stays the same"] = np.concatenate([same_place(places, f[[n - 1]], f[[n + 29]]) for f, n in zip(frames, case.when)])

    if "colour" in cases:
        wall_type = np.array([centre_colour(f[0]) for f in cases["colour"].frames])
        for name, step in (("standing still for 1 s", 20), ("turning away and back", 60)):
            out[f"colour: same after {name}"] = np.array([centre_colour(f[step - 1]) for f in shown["colour"]]) == wall_type

    if "exit" in cases:
        steps = [exit_step(f) for f in shown["exit"]]
        out["exit: pink within 5 steps of the real one"] = np.array(
            [s is not None and abs(s - n) <= LATE for s, n in zip(steps, cases["exit"].when)])
        out["exit: pink at most 2 s late"] = np.array(
            [s is not None and -LATE <= s - n <= 2 * SECOND for s, n in zip(steps, cases["exit"].when)])
    away = [f for test in cases if test != "exit" for f in shown[test]]
    if away:
        out[f"exit: pink where there is no exit (runs of {len(away)})"] = np.array([exit_step(f) is not None for f in away])
    return out


def cell(name, values):
    if values.dtype == bool:
        return f"{values.sum()}/{len(values)}"
    return f"{100 * values.mean():.0f}%"


def picture(cases, shown, path):
    """One start per test: the real game and every model at a few moments."""
    from PIL import Image, ImageDraw

    n, m = (cases[t].when[0] if t in cases else 0 for t in ("wall", "exit"))
    moments = {"circle": [40, 80, 120, 160], "u-turn": [20, 60, 80, 120, 600], "wall": [n, n + 30, n + 40],
               "colour": [20, 40, 60], "exit": [m - 5, m, m + LATE, m + 2 * SECOND]}
    moments = {test: steps for test, steps in moments.items() if test in cases}
    big, left, top = 96, 130, 34
    sheet = Image.new("RGB", (left + sum(big * len(v) + 14 for v in moments.values()), top + big * len(shown)), "white")
    pen, x = ImageDraw.Draw(sheet), left
    for test, steps in moments.items():
        pen.text((x, 4), test, "black")
        for step in steps:
            pen.text((x, 18), f"step {step}", "black")
            for row, frames in enumerate(shown.values()):
                sheet.paste(Image.fromarray(frames[test][0, step // cases[test].every - 1]).resize((big - 2, big - 2), Image.NEAREST), (x, top + row * big))
            x += big
        x += 14
    for row, name in enumerate(shown):
        pen.text((4, top + row * big + big // 2), name, "black")
    sheet.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    ap.add_argument("--tests", nargs="+", choices=TESTS, default=list(TESTS), help="only these, after the models")
    args = ap.parse_args()
    out = Path("outputs/eval/logic")
    out.mkdir(parents=True, exist_ok=True)
    cases = {name: make(np.random.default_rng(0)) for name, make in TESTS.items() if name in args.tests}
    tag = "" if len(cases) == len(TESTS) else "_" + "_".join(cases)

    shown = {"real game": {t: c.frames[:, 1:] for t, c in cases.items()},
             "frozen picture": {t: np.repeat(c.frames[:, :1], c.frames.shape[1] - 1, 1) for t, c in cases.items()}}
    for name, spec in (m.split("=", 1) for m in args.models):
        file = out / f"{name.replace(' ', '_')}{tag}.npz"  # playing takes a while, so the pictures are kept
        keys = b"".join(c.keys.tobytes() + np.array(c.poses).tobytes() for c in cases.values())
        key = str([spec, args.steps, Path(spec.partition(":")[0]).stat().st_mtime, zlib.crc32(keys)])
        if not (file.exists() and str(np.load(file)["key"]) == key):
            model = load_for_play(spec, args.steps, compass=True)
            first = lambda c: np.repeat(start_frames(model, c.frames[:, :1], c.states[:, :1]), CONTEXT, 1)
            made = {t: play(model, first(c), np.pad(c.keys, ((0, 0), (CONTEXT - 1, 0))))
                    [:, c.every - 1 :: c.every] for t, c in cases.items()}  # the 3 keys before the start: none
            np.savez(file, key=key, **made)
            print("played", name, flush=True)
            del model
        saved = np.load(file)
        shown[name] = {t: saved[t] for t in cases}
    torch.cuda.empty_cache()
    picture(cases, {k: v for k, v in shown.items() if k != "frozen picture"}, out / f"logic{tag}.png")

    library = ViewLibrary(cache="data/view_library.npy")
    library.views = torch.from_numpy(library.views).cuda()
    places, results = Places(library), {}
    for name, pictures in shown.items():
        results[name] = score(places, cases, pictures)
        print("scored", name, flush=True)
    np.savez(out / f"scores{tag}.npz", **{f"{n}|{k}": v for n, r in results.items() for k, v in r.items()})
    lines = ["| | " + " | ".join(results) + " |", "|---" * (len(results) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(cell(k, r[k]) for r in results.values()) + " |" for k in results["real game"]]
    (out / f"table{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if len(args.models) >= 2:
        first, second = list(results)[-2:]
        print(f"\n{second} minus {first}, in points [95% range over the starts]")
        for k, a in results[first].items():
            print("  {}: {:+.1f} [{:+.1f}, {:+.1f}]".format(k, *(100 * np.array(difference(results[second][k][:, None] * 1.0, a[:, None] * 1.0)))))
