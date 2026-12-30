"""Baseline: a plain U-Net that predicts the next frame directly, trained with MSE."""
import torch.nn as nn
import torch.nn.functional as F

from model.dataset import ACTIONS, HISTORY
from model.unet import UNet


class Baseline(nn.Module):
    history, past_actions = HISTORY, 0

    def __init__(self, channels=(64, 128, 256, 256), blocks=2, cond_dim=256):
        super().__init__()
        self.action = nn.Sequential(nn.Embedding(len(ACTIONS), cond_dim), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.unet = UNet(3 * len(HISTORY), 3, channels, blocks, cond_dim)

    # Every model has these two methods; train.py, sample.py and eval/ need nothing else.
    def predict(self, context, action):
        """context (B, 12, 64, 64) and action (B,) -> next frame (B, 3, 64, 64) in [-1, 1]."""
        return self.unet(context, self.action(action)).float().tanh()

    def loss(self, context, action, target):
        return F.mse_loss(self.predict(context, action), target)
