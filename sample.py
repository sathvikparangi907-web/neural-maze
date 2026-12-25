"""Let a model run on its own output."""
import torch


@torch.no_grad()
def rollout(model, context, actions):
    """Start from 4 real frames (12, 64, 64), then feed the model its own frames.

    Returns one predicted frame per action: (len(actions), 3, 64, 64) in [-1, 1].
    """
    history, frames = context[None], []
    for action in actions:
        frame = model.predict(history, action[None])
        history = torch.cat([history[:, 3:], frame], dim=1)  # drop the oldest frame
        frames.append(frame[0])
    return torch.stack(frames)
