"""How many frames per second can a model be played at? (Euler; the weights do not matter)

    python -m eval.speed configs/edm.yaml configs/edm_30m.yaml
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from sample import History
from train import MODELS


@torch.no_grad()
def frame_times(model, frames=200, warmup=30):
    """Seconds per frame of the play loop: sample, update the history, copy the picture to the CPU."""
    nothing = torch.zeros(1, 3, dtype=torch.long, device="cuda")
    history, times = History(model, torch.zeros(1, 12, 64, 64, device="cuda"), nothing), []
    for i in range(warmup + frames):
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            action = torch.tensor([i % 5], device="cuda")
            frame = model.predict(*history.inputs(action))
        history.add(frame, action)
        ((frame[0] + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()  # waits for the GPU
        times.append(time.perf_counter() - start)
    return np.array(times[warmup:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", type=Path, nargs="+")
    args = ap.parse_args()
    print(f"{'model':16s}{'params':>8s}{'compile':>9s}{'steps':>7s}{'median ms':>11s}{'slowest 5%':>12s}{'FPS':>6s}")
    for path in args.configs:
        cfg = yaml.safe_load(path.read_text())
        model = MODELS[cfg["model"]](**cfg["model_args"]).cuda().eval()
        size = sum(p.numel() for p in model.parameters()) / 1e6
        for compiled in (False, True):
            if compiled:
                model.unet.compile(mode="reduce-overhead")
            for steps in (1, 2, 3, 4):
                model.sampling_steps = steps
                t = 1000 * frame_times(model)
                print(f"{cfg['name']:16s}{size:7.1f}M{'yes' if compiled else 'no':>9s}{steps:7d}{np.median(t):11.1f}"
                      f"{np.quantile(t, 0.95):12.1f}{1000 / t.mean():6.0f}", flush=True)
