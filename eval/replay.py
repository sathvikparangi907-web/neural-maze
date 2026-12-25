"""Real game next to the model running on its own output.

    python -m eval.replay checkpoints/baseline/last.pt --frames 100
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data.inspect_data import save_gif
from model.dataset import FrameDataset
from sample import rollout
from train import load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="which validation sample to start from")
    args = ap.parse_args()
    model, data = load_model(args.ckpt, "cuda"), FrameDataset("data/maze_500k.h5", "val")
    i = data.index[args.start]
    if data.index[args.start + args.frames - 1] != i + args.frames - 1:
        raise SystemExit("the episode ends too soon: choose another --start")
    context, _, _ = data.batch(np.array([args.start]), "cuda")
    actions = torch.from_numpy(data.actions[i : i + args.frames].astype(np.int64)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        frames = rollout(model, context[0], actions)
    neural = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    real = data.frames[i + 1 : i + 1 + args.frames]
    gap = np.full((args.frames, 64, 4, 3), 255, dtype=np.uint8)
    out = Path(f"outputs/model/{args.ckpt.parent.name}_rollout_{args.start}.gif")
    save_gif(out, np.concatenate([real, gap, neural], axis=2))  # left: real, right: neural
    error = ((neural / 127.5 - real / 127.5) ** 2).mean((1, 2, 3))
    print("error at frame 1, 10, 25, 50, 100:", *(f"{error[k - 1]:.4f}" for k in (1, 10, 25, 50, 100) if k <= args.frames))
    print("saved", out)
