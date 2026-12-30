"""The real game next to one or more models running on their own output.

    python -m eval.replay baseline=checkpoints/baseline/final.pt diffusion=checkpoints/edm/final.pt --start 5000
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data.inspect_data import save_gif
from eval.metrics import load_for_play
from model.dataset import FrameDataset
from sample import rollout


def label(text):
    """A white strip with a name, to put above a column of the GIF."""
    strip = Image.new("RGB", (64, 12), "white")
    ImageDraw.Draw(strip).text((2, 0), text, fill="black")
    return np.array(strip)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint or name=checkpoint:context_noise_level")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="which validation sample to start from")
    ap.add_argument("--steps", type=int, default=3, help="sampling steps")
    ap.add_argument("--out", type=Path, default=Path("outputs/eval"))
    args = ap.parse_args()
    data = FrameDataset("data/maze_500k.h5", "val")
    i = data.index[args.start]
    if data.index[args.start + args.frames - 1] != i + args.frames - 1:
        raise SystemExit("the episode ends too soon: choose another --start")
    context, _, _ = data.batch(np.array([args.start]), "cuda")
    keys = torch.from_numpy(data.actions[i - 3 : i + args.frames].astype(np.int64)).cuda()[None]
    columns = {"real": data.frames[i + 1 : i + 1 + args.frames]}
    for name, spec in (m.split("=", 1) for m in args.models):
        torch.manual_seed(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            frames = torch.cat(list(rollout(load_for_play(spec, args.steps), context, keys[:, :3], keys[:, 3:])))
        columns[name] = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    strips = [np.concatenate([np.repeat(label(name)[None], args.frames, 0), frames], axis=1)
              for name, frames in columns.items()]
    gap = np.full((args.frames, 76, 4, 3), 255, dtype=np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"rollout_{args.start}.gif"
    save_gif(path, np.concatenate([part for strip in strips for part in (gap, strip)][1:], axis=2), scale=2)
    print("saved", path)
