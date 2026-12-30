# Neural Maze

A neural network that learns to be a video game. It sees the last few frames and the key you pressed, and draws the next
frame itself. The game it learns is a small first-person maze.

![The real game next to four versions of the model, all given the same key presses](results/drift/rollout_12000.gif)

## Where it stands

- **It draws convincing views.** Over 500 frames, 89% of the best diffusion model's frames look like a real view of the
  maze, against 49% for a plain U-Net.
- **It still gets lost.** After about 50 frames it is usually showing the wrong part of the maze. I'm now testing whether
  a longer memory fixes that.
- **You can't play inside the model yet.** The real maze is playable.

The full results are in [`results/`](results/).

## Run it

Built with Python on WSL2 Ubuntu. Training needs an NVIDIA GPU.

```bash
git clone https://github.com/sathvikparangi907-web/neural-maze
cd neural-maze
pip install numpy pygame h5py pyyaml torch torchvision tqdm wandb lpips matplotlib imageio pytest
```

Play the real maze with W/A/S/D or the arrow keys:

```bash
python -m game.play_real
```

Record the training data, then train the diffusion model (the trained models are not in this repo):

```bash
python -m data.collect --frames 500000 --workers 4 --out data/maze_500k.h5
python -m data.split data/maze_500k.h5
python train.py --config configs/edm.yaml --no-wandb
```

Inspired by [DIAMOND](https://arxiv.org/abs/2405.12399), [GameNGen](https://arxiv.org/abs/2408.14837) and
[World Models](https://arxiv.org/abs/1803.10122).
