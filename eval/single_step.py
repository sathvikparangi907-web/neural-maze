"""Is the model better than repeating the last frame? python -m eval.single_step checkpoints/baseline/last.pt"""
import argparse

import numpy as np
import torch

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    args = ap.parse_args()
    model = load_model(args.ckpt, "cuda")
    data = FrameDataset("data/maze_500k.h5", "val", history=model.history, past_actions=model.past_actions)
    table = compare_with_copying(model, data, "cuda")
    print(f"{'action':9s}{'samples':>8s}{'model error':>13s}{'copy error':>12s}   (validation set, mean squared error)")
    for name, row in table.items():
        note = f"{row['copy'] / row['model']:.0f}x better" if row["copy"] else "copying is perfect here: nothing moves"
        print(f"{name:9s}{row['samples']:8d}{row['model']:13.6f}{row['copy']:12.6f}   {note}")
