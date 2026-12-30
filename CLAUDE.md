# Neural Maze — project brief

## What this is
A playable world model: a diffusion neural network that IS the game. No game code
runs at play time. The model sees the last 4 frames + the player's key press and
generates the next frame, ~20 times a second. The game being simulated is a tiny
first-person maze (Wolfenstein-style raycaster) at 64x64 pixels.
Inspired by DIAMOND (2024), GameNGen (2024), World Models (2018).

## MVP (must ship)
- One fixed 12x12 maze, 64x64 RGB frames
- Playable live on my laptop (RTX 4050, 6 GB VRAM) at 15+ FPS
- Visually stable for 30+ seconds, including a U-turn and walking back

Everything else is a bonus.

## The real game (used only to generate training data)
- Grid map: 0 = floor, 1-4 = coloured wall types (landmarks), 9 = exit
- Player: float (x, y), angle; FOV ~66 degrees
- Rendering: one ray per screen column (64 rays), DDA grid traversal,
  PERPENDICULAR distance (no fisheye), wall height = 64 / dist,
  distance shading 1/(1+0.15*dist), N/S faces x0.7, flat ceiling/floor colours
- Actions (5, discrete): 0 none, 1 forward 0.12 cells, 2 back 0.12,
  3 turn left 4.5 deg, 4 turn right 4.5 deg (80 turns = 360 deg)
- Collision: check x and y separately with 0.2 margin (slide along walls)
- Exit cell -> episode done; that last frame is entirely the exit colour (pink).
  Max 2000 steps per episode. Runs at 20 Hz.
- Must be headless, NumPy-vectorised (Numba if needed), > 2000 FPS on one core

## Data
- Bots (share of frames): sticky random (38%), BFS explorer (32%), spinner doing
  360s (15%), exit seeker (15%); every bot takes a random action with p=0.1
- Random start positions and angles; starts and explorer targets are the least
  visited cells so far. Recorded episodes are at most 600 steps.
- HDF5: frames (N,64,64,3) uint8 lzf chunked by 256; actions (N,) int8
  (action taken after frame i, -1 on last frame); episode_starts (E,);
  state (N,3) float32 x,y,angle (evaluation only, never a model input)
- 500k-1M frames. Split by EPISODE: 90/5/5 train/val/test
- Coverage target: every floor cell >= 1% of frames, every action >= 8%

## Model
- Baseline: plain U-Net, 12 ch in (4 frames) -> 3 ch out, MSE. Kept for comparison.
- Main: EDM diffusion U-Net (Karras 2022 preconditioning, sigma_data=0.5)
  - Input: noisy target (3 ch) + 4 context frames (12 ch) = 15 ch, values in [-1,1]
  - Conditioning: noise-level emb + action emb + context-noise-level emb -> MLP ->
    adaptive GroupNorm scale/shift in every residual block
  - Channels ~64/128/256/256, attention at 16x16 and 8x8, ~10M (debug) to ~30M params
  - Training: log-normal sigma (P_mean=-1.2, P_std=1.2), EDM loss weight,
    AdamW lr 1e-4..2e-4, batch 64-128, bf16, grad clip 1.0, EMA 0.999
  - Context-noise augmentation (GameNGen trick): per sample, level 0 with p=0.3
    else U(0, 0.7), added to context frames, level fed to the network
  - Action dropout 10% (null token) for optional classifier-free guidance
- Sampler: Karras schedule (sigma_max 80, sigma_min 0.002, rho 7), Euler/Heun,
  target 2-4 steps at play time

## Play loop
Seed with 4 real frames -> read key -> sample next frame -> show (8x upscale) ->
push into history, drop oldest -> repeat. Side-by-side mode: real game and
neural game get the same keys.
Speed-ups in order: fewer steps, fp16/bf16 autocast, torch.compile
(reduce-overhead), keep history on GPU, smaller model.

## Research / evaluation
- Drift: PSNR + LPIPS vs rollout length (frames 10..500), 100 test episodes,
  with vs without context noise, vs baseline
- Logic/memory tests (real vs neural with same action script):
  360 spin, U-turn and back, wall collision, landmark colour,
  exit (the all-pink frame appears; do not test for a reset)
- Ablations: context noise on/off; context 4/8/16 or strided
  (t, t-1, t-2, t-4, t-8, t-16); sampling steps 1/2/4/8; diffusion vs baseline;
  random-only vs full bot mix
- Stretch goal: PPO agent (stable-baselines3) trained only inside the world
  model (reward/done head predicts exit), then tested in the real game

## Repo layout
```
game/     maze_env.py, maps.py, play_real.py
data/     bots.py, collect.py, merge.py, inspect_data.py, verify.py,
          split.py, splits.json (maze_500k.h5 is not in git)
model/    dataset.py, baseline.py, unet.py, edm.py
train.py, sample.py, play_neural.py, watch_bot.py
eval/     replay.py, metrics.py, logic_tests.py
configs/  (YAML per experiment)
notebooks/kaggle_train.ipynb
tests/
LOG.md
```

## Environment
- Laptop: WSL2 Ubuntu, Python 3.11/3.12 venv, PyTorch CUDA, RTX 4050 6 GB
- Long training on Kaggle GPUs: checkpoint every 30 min, always support --resume
- Tracking: Weights & Biases project "neural-maze"
- Packages: torch numpy pygame h5py tqdm wandb lpips matplotlib imageio pyyaml
  (later: numba, gymnasium, stable-baselines3)

## Timeline (18 weeks)
- W1-2: setup, papers, MNIST diffusion warm-up
- W2-4: game, bots, dataset
- W4-8: baseline + diffusion model (milestone: correct single-step predictions)
- W8-11: rollouts, context noise, metrics, logic tests (milestone: 600 stable frames)
- W11-13: live play + speed (MVP: 15+ FPS)
- W14-18: memory experiment, RL in dream, ablations, demo video, README, blog post

## How I want to work
- Build the smallest version, test it, commit, then move on
- Every model must first overfit 1,000 samples on the laptop before scaling
- One change per experiment; fix seeds; save images/GIFs constantly

Current phase: Week 14-18: memory experiment. Missing memory plays a part in getting lost (results/memory). Next: train memory_frames and memory_actions (scripts/train_overnight.sh), then compare them with the context-noise model
