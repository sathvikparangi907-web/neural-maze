# Neural Maze

A neural network that learns to be a video game. It sees the last few frames and the key you pressed, and draws the next
frame itself. The game it learns is a small first-person maze.

![The real game on the left and the AI game on the right, both given the same key presses](results/live/side_by_side.gif)

Left: the real game. Right: the neural network, with the same keys. It starts from 4 real frames and then only sees its
own pictures. **Both sides match at first, then the AI loses its place** and shows another part of the maze.

## Where it stands

- **You can play inside it**, at 20 steps per second on a laptop RTX 4050.
- **It draws convincing views.** Over 500 frames, 89% of the default model's frames look like a real view of the maze,
  against 49% for a plain U-Net.
- **It still loses its place.** After about 50 frames it is usually showing the wrong part of the maze. Giving it a longer
  memory did not fix that.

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
cp checkpoints/edm/last.pt checkpoints/edm/final.pt
python train.py --config configs/edm_noise.yaml --no-wandb
```

Play the real game and the AI game side by side (R restarts both, T gives the AI fresh real frames):

```bash
python play_neural.py
```

Inspired by [DIAMOND](https://arxiv.org/abs/2405.12399), [GameNGen](https://arxiv.org/abs/2408.14837) and
[World Models](https://arxiv.org/abs/1803.10122).
