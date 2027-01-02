"""Is the model better than repeating the last frame? python -m eval.single_step checkpoints/baseline/last.pt

With more checkpoints: their one-step loss on the same samples and noise, and the last minus the one before.
The loss is over the whole picture, so do not compare a model with a compass strip with one without.
"""
import argparse

import h5py
import numpy as np
import torch

from eval.ambiguity import group_difference
from model.dataset import ACTIONS, FrameDataset
from train import load_model


@torch.no_grad()
def compare_with_copying(model, data, device, batch=256):
    """Mean squared error per action, for the model and for repeating the last frame."""
    errors, actions = [], []
    for ks in np.array_split(np.arange(len(data)), -(-len(data) // batch)):
        context, action, target = data.batch(ks, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            guess = model.predict(context, action)
        errors.append(torch.stack([((g - target) ** 2).mean((1, 2, 3)) for g in (guess, context[:, -3:])], 1).cpu())
        actions.append(action.view(len(action), -1)[:, -1].cpu())
    errors, actions = torch.cat(errors), torch.cat(actions)
    return {name: {"samples": int((actions == a).sum()), "model": errors[actions == a, 0].mean().item(),
                   "copy": errors[actions == a, 1].mean().item()} for a, name in enumerate(ACTIONS)}


@torch.no_grad()
def sample_losses(model, data, ks, device):
    """The training loss of every sample on its own, with the same noise for every model."""
    torch.manual_seed(0)
    with torch.autocast(device, dtype=torch.bfloat16):
        return torch.stack([model.loss(*data.batch(ks[i : i + 1], device)) for i in range(len(ks))]).cpu().numpy()


def compare_losses(paths, samples=2048):
    losses = []
    for path in paths:
        model = load_model(path, "cuda")
        data = FrameDataset("data/maze_500k.h5", "val", history=model.history, past_actions=model.past_actions,
                            compass=model.compass)
        ks = np.random.default_rng(0).choice(len(data), samples, replace=False)  # as in train.py
        losses.append(sample_losses(model, data, ks, "cuda"))
        print(f"{path}: one-step loss {losses[-1].mean():.6f}", flush=True)
    with h5py.File("data/maze_500k.h5") as f:
        episode = np.searchsorted(f["episode_starts"][:], data.index[ks], side="right")
    episode = np.unique(episode, return_inverse=True)[1]
    change = group_difference(losses[-1] - losses[-2], episode, np.ones(samples))
    print("last minus the one before: {:+.6f} [{:+.6f}, {:+.6f}] (95% interval over episodes)".format(*change))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    args = ap.parse_args()
    if len(args.ckpt) > 1:
        compare_losses(args.ckpt)
        raise SystemExit
    model = load_model(args.ckpt[0], "cuda")
    data = FrameDataset("data/maze_500k.h5", "val", history=model.history, past_actions=model.past_actions,
                            compass=model.compass)
    table = compare_with_copying(model, data, "cuda")
    print(f"{'action':9s}{'samples':>8s}{'model error':>13s}{'copy error':>12s}   (validation set, mean squared error)")
    for name, row in table.items():
        note = f"{row['copy'] / row['model']:.0f}x better" if row["copy"] else "copying is perfect here: nothing moves"
        print(f"{name:9s}{row['samples']:8d}{row['model']:13.6f}{row['copy']:12.6f}   {note}")
