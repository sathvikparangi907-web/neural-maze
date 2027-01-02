"""Train a model from a config file.

    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --resume         # continue after a stop
    python train.py --config configs/baseline.yaml --overfit 1000   # can it learn 1,000 samples?

A model needs two methods, loss(context, action, target) and predict(context, action),
and a line in MODELS. Checkpoints go to checkpoints/<name>/last.pt.
"""
import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.utils import make_grid, save_image

from model.baseline import Baseline
from model.dataset import CONTEXT, HISTORY, FrameDataset
from model.edm import EDM

MODELS = {"baseline": Baseline, "edm": EDM}
PLAY_STEPS, PLAY_NOISE = 3, 0.1  # sampling steps and context noise, as in play_neural.py


def load_model(path, device):
    """The model from a checkpoint with its EMA weights, ready to predict."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = MODELS[saved["config"]["model"]](**saved["config"]["model_args"]).to(device)
    model.load_state_dict(saved["ema"])
    model.compass = saved["config"].get("compass", False)  # trained on pictures with the compass strip
    return model.eval()


def add_memory(saved, model):
    """Fit a checkpoint into a model that sees more past frames and actions, which start with no effect."""
    first, fresh = "unet.inp.weight", model.state_dict()
    old = saved["config"]["model_args"].get("history", HISTORY)
    for part in ("model", "ema"):
        weight = torch.zeros_like(fresh[first])
        weight[:, :3] = saved[part][first][:, :3]  # the noisy next frame
        for i, steps_back in enumerate(model.history):
            if steps_back in old:
                j = old.index(steps_back)
                weight[:, 3 + 3 * i : 6 + 3 * i] = saved[part][first][:, 3 + 3 * j : 6 + 3 * j]
        saved[part] = fresh | saved[part] | {first: weight}
    # AdamW numbers the parameters in order. The changed layer starts over; new ones come last and have no state yet.
    names = [name for name, _ in model.named_parameters()]
    del saved["opt"]["state"][names.index(first)]
    saved["opt"]["param_groups"][0]["params"] = list(range(len(names)))


@torch.no_grad()
def own_pictures(player, frames, actions, age, device, limit=float("inf")):
    """A training batch where the newest frames of the past were made by the player itself.

    frames, actions, age: from FrameDataset.read(ks, own). The player starts `own` steps back from
    the real past and presses the recorded keys; the target stays the real next frame.
    limit: if the newest picture is further than this from the real one (mean squared error), the
    sample keeps its real frames. Its pictures show another place by then, so the real next frame
    would teach the model to jump, or to mix two places.
    Returns the same as FrameDataset.batch.
    """
    frames = torch.from_numpy(frames).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
    actions, age = torch.from_numpy(actions).to(device), torch.from_numpy(age).to(device)
    back, own = torch.tensor(player.history, device=device), actions.shape[1] - player.past_actions - 1
    real = frames.clone()
    for n in range(own):
        now = frames.shape[1] - 2 - own + n
        made = player.predict(frames[:, now - back].flatten(1, 2), actions[:, n : n + player.past_actions + 1])
        playing = age - own + n >= CONTEXT - 1  # the game starts from 4 real frames, so those stay
        frames[:, now + 1] = torch.where(playing.view(-1, 1, 1, 1), made.float(), frames[:, now + 1])
    close = ((frames[:, -2] - real[:, -2]) ** 2).mean((1, 2, 3)) <= limit
    frames = torch.where(close.view(-1, 1, 1, 1, 1), frames, real)
    return frames[:, frames.shape[1] - 2 - back].flatten(1, 2), actions[:, own:], frames[:, -1]


@torch.no_grad()
def picture(model, data, ks, device):
    """One row per sample: last frame | prediction | real next frame."""
    context, action, target = data.batch(ks, device)
    rows = torch.stack([context[:, -3:], model.predict(context, action), target], dim=1)
    return make_grid(rows.flatten(0, 1).clamp(-1, 1).cpu() / 2 + 0.5, nrow=3, padding=3, pad_value=1)


@torch.no_grad()
def average_loss(model, data, ks, device, batch=256):
    torch.manual_seed(0)  # the same noise every time, so diffusion losses can be compared
    losses = [model.loss(*data.batch(part, device)).item() * len(part) for part in np.array_split(ks, -(-len(ks) // batch))]
    return sum(losses) / len(ks)


def train(cfg, ckpt_dir, resume=False, overfit=None, device="cuda", wandb_mode="online"):
    import wandb

    ckpt = Path(ckpt_dir) / "last.pt"
    if ckpt.exists() and not resume:
        raise FileExistsError(f"{ckpt} exists: use --resume, or delete it to start over")
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    memory = {k: cfg["model_args"][k] for k in ("history", "past_actions") if k in cfg["model_args"]}
    dataset = lambda split, limit=None: FrameDataset(cfg["data"], split, cfg["splits"], limit, cfg.get("cache_dir"),
                                                     compass=cfg.get("compass", False), **memory)
    data = dataset("train", overfit)
    val = data if overfit else dataset("val")
    pick = np.random.default_rng(0).choice(len(val), min(len(val), cfg["val_samples"]), replace=False)

    torch.manual_seed(cfg["seed"])
    model = MODELS[cfg["model"]](**cfg["model_args"]).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    if cfg.get("compile"):
        model.unet.compile()  # about 1.7x faster; the first steps are slow
    most_own = cfg.get("own_pictures", 0)  # train on up to this many of the model's own pictures
    if most_own:  # the smoothed weights make them, with the settings used for playing
        ema.sampling_steps, ema.play_noise = PLAY_STEPS, PLAY_NOISE
        if cfg.get("compile"):
            ema.unet.compile(dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    step, run_id = 0, None
    start = ckpt if resume and ckpt.exists() else cfg.get("init_from")  # fine-tuning carries on from another run
    if start:
        saved = torch.load(start, map_location=device, weights_only=True)
        if saved["config"]["model_args"].get("history", HISTORY) != cfg["model_args"].get("history", HISTORY):
            add_memory(saved, model)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        step, run_id = saved["step"], saved["wandb_id"] if start == ckpt else None
        print(f"continuing {start} from step {step}")
    run = wandb.init(project="neural-maze", name=cfg["name"], config=cfg, id=run_id, resume="allow", mode=wandb_mode)
    print(f"{cfg['name']}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{len(data):,} samples, {cfg['steps']} steps", flush=True)

    def save():
        partial = ckpt.with_suffix(".partial")  # so a crash while saving can't ruin the last checkpoint
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "config": cfg, "wandb_id": run.id}, partial)
        partial.replace(ckpt)

    def read_batch(step):
        # Samples and noise depend only on the seed and the step, so --resume changes nothing.
        rng = np.random.default_rng([cfg["seed"], step])
        ks = rng.integers(len(data), size=cfg["batch"])  # drawn first: the same samples with and without own pictures
        normal = not most_own or rng.random() < cfg["normal_steps"]
        return data.read(ks, 0 if normal else int(rng.integers(1, most_own + 1)))

    loader = ThreadPoolExecutor(1)  # reads the next batch while the GPU works on this one
    waiting = loader.submit(read_batch, step)
    autocast = lambda: torch.autocast(device, dtype=torch.bfloat16)
    total, count, clock, last_save = 0.0, 0, time.time(), time.time()
    try:
        while step < cfg["steps"]:
            batch, waiting = waiting.result(), loader.submit(read_batch, step + 1)
            seed = cfg["seed"] * 1_000_003 + step
            with autocast():
                if len(batch) == 3:
                    torch.manual_seed(seed + 10**12)  # other random numbers than the loss below
                    batch = own_pictures(ema, *batch, device, cfg["own_limit"])
                else:
                    batch = data.to_tensors(*batch, device)
                torch.manual_seed(seed)
                loss = model.loss(*batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            decay = min(cfg["ema"], step / (step + 10))  # a short memory at the start
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)

            total, count = total + loss.detach(), count + 1
            if step % cfg["log_every"] == 0:
                speed = count / (time.time() - clock)
                run.log({"loss": (total / count).item(), "steps_per_second": speed}, step=step)
                print(f"step {step:6d}  loss {total / count:.6f}  {speed:.1f} it/s", flush=True)
                total, count, clock = 0.0, 0, time.time()
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                with autocast():
                    val_loss = average_loss(ema, val, pick, device)
                    grid = picture(ema, val, pick[:8], device)
                run.log({"val_loss": val_loss, "samples": wandb.Image(grid)}, step=step)
                print(f"step {step:6d}  val loss {val_loss:.6f}", flush=True)
                clock = time.time()
            if time.time() - last_save > 60 * cfg["ckpt_minutes"]:
                save()
                last_save = time.time()
    finally:  # also after Ctrl+C
        loader.shutdown()
        save()
        run.finish()
    return ema, val, pick


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-dir", type=Path)
    ap.add_argument("--steps", type=int, help="instead of the number in the config")
    ap.add_argument("--overfit", type=int, metavar="N", help="train on the first N samples only, batch 32")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.overfit:
        cfg |= {"name": cfg["name"] + "-overfit", "batch": 32, "log_every": 500, "val_every": 10**9}
    if args.steps:
        cfg["steps"] = args.steps
    ema, val, pick = train(cfg, args.ckpt_dir or Path("checkpoints") / cfg["name"], args.resume, args.overfit,
                           wandb_mode="disabled" if args.no_wandb else "online")
    path = Path(f"outputs/{'overfit_' if args.overfit else 'model/'}{cfg['model']}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.nn.functional.interpolate(picture(ema, val, pick[:8], "cuda")[None], scale_factor=2), path)
    print("saved", path)
