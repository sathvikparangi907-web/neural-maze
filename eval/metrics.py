"""How long does a model stay right when it runs on its own output?

    python -m eval.metrics baseline=checkpoints/baseline/final.pt diffusion=checkpoints/edm/final.pt
    python -m eval.metrics --set val noise_0.1=checkpoints/edm_noise/last.pt:0.1    # context noise 0.1

Every episode starts from 4 real frames; then the model plays 500 steps with the recorded
actions. Scores are saved per episode in outputs/eval/<set>/ and used again next time.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data.drift_set import PATH as DRIFT_SET
from eval.views import VALID, ViewLibrary, right_place
from model.dataset import CONTEXT
from sample import rollout
from train import load_model

FRAMES, VIEW_EVERY = 500, 10
SCORES = {"psnr": "PSNR (dB)", "lpips": "LPIPS", "valid": "Valid view (%)", "right": "Right place (%)"}


def load_episodes(path, chosen=None, length=CONTEXT + FRAMES):
    """The first `length` frames, actions and states of every episode that is long enough."""
    with h5py.File(path) as f:
        starts = f["episode_starts"][:]
        ends = np.append(starts[1:], len(f["frames"]))
        chosen = range(len(starts)) if chosen is None else chosen
        parts = [slice(starts[e], starts[e] + length) for e in chosen if ends[e] - starts[e] >= length]
        return tuple(np.stack([f[key][p] for p in parts]) for key in ("frames", "actions", "state"))


def to_model(frames, device):
    """uint8 (B, 64, 64, 3) -> [-1, 1] (B, 3, 64, 64)"""
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


def load_for_play(spec, steps):
    """'path' or 'path:context noise level' -> model ready to play."""
    path, _, level = spec.partition(":")
    model = load_model(path, "cuda")
    model.sampling_steps, model.play_noise = steps, float(level or 0)  # the baseline ignores both
    return model


def load_lpips(device="cuda"):
    import lpips
    net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
    # An old file format that needs weights_only=False. It is part of the installed lpips package.
    weights = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
    net = net.eval().to(device)
    return lambda a, b: net(a, b).flatten()


@torch.no_grad()
def evaluate(model, frames, actions, states, library, lpips, device="cuda"):
    """Per episode: psnr and lpips for every frame, and the view scores for every 10th frame."""
    torch.manual_seed(0)
    context = torch.cat([to_model(frames[:, i], device) for i in range(CONTEXT)], 1)
    keys = torch.from_numpy(actions[:, :-1].astype(np.int64)).to(device)
    psnr, similar, kept = [], [], []
    with torch.autocast(device, dtype=torch.bfloat16):
        for t, guess in enumerate(rollout(model, context, keys[:, : CONTEXT - 1], keys[:, CONTEXT - 1 :])):
            guess = ((guess.clamp(-1, 1) + 1) * 127.5).round()  # score what the player would see
            real = to_model(frames[:, CONTEXT + t], device)
            error = ((guess / 127.5 - 1 - real) ** 2).mean((1, 2, 3)).float() / 4  # /4: pixels on [0, 1]
            psnr.append(-10 * error.clamp(min=1e-6).log10())  # at most 60 dB, or one perfect frame would be infinite
            similar.append(lpips(guess / 127.5 - 1, real).float())
            if (t + 1) % VIEW_EVERY == 0:
                kept.append((guess.byte().permute(0, 2, 3, 1).cpu().numpy(), states[:, CONTEXT + t]))
    view = library.match(np.concatenate([k[0] for k in kept]), np.concatenate([k[1] for k in kept]))
    return {"psnr": torch.stack(psnr, 1).cpu().numpy(), "lpips": torch.stack(similar, 1).cpu().numpy(),
            "view": view.reshape(len(kept), len(frames), 3).swapaxes(0, 1)}


def score_real(shown, frames, states, library, lpips):
    """The same scores for real frames `shown` instead of a model's."""
    class Player:
        t = CONTEXT

        def predict(self, context, action):
            self.t += 1
            return to_model(shown[:, self.t - 1], "cuda")

    return evaluate(Player(), frames, np.zeros(frames.shape[:2]), states, library, lpips)


def curves(result):
    """Episode x frame, for all four scores."""
    distance, cells, degrees = np.moveaxis(result["view"], -1, 0)
    return {"psnr": result["psnr"], "lpips": result["lpips"], "valid": 100.0 * (distance <= VALID),
            "right": 100.0 * right_place(cells, degrees)}


def difference(a, b, seed=0):
    """Mean of a - b over the same episodes, with a 95% interval (episodes drawn again 10,000 times)."""
    d = a.mean(1) - b.mean(1)
    again = d[np.random.default_rng(seed).integers(len(d), size=(10_000, len(d)))].mean(1)
    return d.mean(), *np.quantile(again, [0.025, 0.975])


def table(results):
    head = ["frames 1-500", "PSNR", "@1", "@100", "@500", "LPIPS", "@100", "@500", "valid %", "distance",
            "right place %", "@10", "@50", "@100", "@500"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, result in results.items():
        c = {k: v.mean(0) for k, v in curves(result).items()}
        at = lambda k, n: c[k][n // VIEW_EVERY - 1]
        cells = [f"{c['psnr'].mean():.1f}", *(f"{c['psnr'][n - 1]:.1f}" for n in (1, 100, 500)),
                 f"{c['lpips'].mean():.3f}", *(f"{c['lpips'][n - 1]:.3f}" for n in (100, 500)),
                 f"{c['valid'].mean():.0f}", f"{np.median(result['view'][..., 0]):.4f}",
                 f"{c['right'].mean():.1f}", *(f"{at('right', n):.0f}" for n in (10, 50, 100, 500))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(results, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, line = "#191919", "#666666", "#e7e7e7"
    colours = iter(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
    style = {name: {"color": soft, "linestyle": ":" if name == "real" else "--", "linewidth": 1.5}
             if name.startswith("real") else {"color": next(colours), "linewidth": 2} for name in results}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    fig.suptitle(title, color=ink, fontsize=14, x=0.01, ha="left")
    note = {"psnr": "higher is better", "lpips": "lower is better", "valid": "looks like some real view",
            "right": "best match within 0.5 cells and 15 degrees of the truth"}
    for ax, (key, label) in zip(axes.flat, SCORES.items()):
        for name, result in results.items():
            if name == "real" and key in ("psnr", "lpips"):
                continue  # perfect by definition; it would squash the other lines
            y = curves(result)[key].mean(0)
            x = np.arange(1, FRAMES + 1) if len(y) == FRAMES else np.arange(1, len(y) + 1) * VIEW_EVERY
            ax.plot(x, y, label=name, **style[name])
        ax.set_title(f"{label}: {note[key]}", color=ink, fontsize=11, loc="left")
        ax.set_xlabel("frame number", color=soft)
        ax.set_xlim(0, FRAMES)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(line)
        ax.tick_params(colors=soft, length=0)
        ax.grid(axis="y", color=line, linewidth=0.8)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="outside lower center", ncols=len(results), frameon=False)
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--set", choices=["drift", "val"], default="drift")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    args = ap.parse_args()
    out = Path("outputs/eval") / args.set
    out.mkdir(parents=True, exist_ok=True)
    val = json.loads(Path("data/splits.json").read_text())["val"]
    frames, actions, states = load_episodes(DRIFT_SET) if args.set == "drift" else load_episodes("data/maze_500k.h5", val)
    title = f"{len(frames)} {'drift test' if args.set == 'drift' else 'validation'} episodes, {args.steps} sampling steps"
    print(title, flush=True)

    jobs = {"real": None, "real, other episode": None} | dict(m.split("=", 1) for m in args.models)
    results, library, lpips = {}, None, None
    for name, spec in jobs.items():
        # The file remembers what was scored, so a changed checkpoint or setting is never mixed up.
        key = str([spec, args.steps, Path(spec.partition(":")[0]).stat().st_mtime]) if spec else name
        file = out / f"{name.replace(', ', '_').replace(' ', '_')}.npz"
        if not (file.exists() and str(np.load(file)["key"]) == key):
            library, lpips = library or ViewLibrary(cache="data/view_library.npy"), lpips or load_lpips()
            if spec:
                result = evaluate(load_for_play(spec, args.steps), frames, actions, states, library, lpips)
            else:
                result = score_real(frames if name == "real" else np.roll(frames, 1, axis=0), frames, states, library, lpips)
            np.savez(file, key=key, **result)
            print("scored", name, flush=True)
        results[name] = np.load(file)
    text = table(results)
    print(text)
    (out / "table.md").write_text(f"{title}\n\n{text}\n")
    plot(results, out / "drift.png", title)
    names = [n for n, spec in jobs.items() if spec]
    if len(names) > 1:
        print(f"\ndifference from {names[-1]} (95% interval over episodes; no 0 inside = a real difference)")
        for other in names[:-1]:
            a, b = curves(results[names[-1]]), curves(results[other])
            print(f"  minus {other:12s}", "  ".join(f"{k} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  for k in SCORES for m, lo, hi in [difference(a[k], b[k])]))
    print("saved", out / "drift.png")
