# "Before" results: plain U-Net baseline

9.1M parameters, 65,000 steps, batch 64 (`configs/baseline.yaml`), EMA weights.
Checkpoint (not in git): `checkpoints/baseline/final.pt`. Errors are mean squared error on [-1, 1] pixels.

## One step, validation set (`python -m eval.single_step`)

| Action | Samples | Model error | Copying the last frame | |
|---|---|---|---|---|
| none | 2,082 | 0.000030 | 0 | copying is perfect: nothing moves |
| forward | 8,844 | 0.001268 | 0.012549 | 10x better |
| back | 2,286 | 0.002136 | 0.009314 | 4x better |
| left | 6,501 | 0.000877 | 0.019353 | 22x better |
| right | 7,326 | 0.000874 | 0.019475 | 22x better |

`baseline.png`: last frame, prediction, real next frame.

## 100 frames on its own output (`python -m eval.replay --start K`)

| Start | Frame 1 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| 0 | 0.0001 | 0.0243 | 0.0718 | 0.0127 | 0.1056 |
| 5000 | 0.0004 | 0.0040 | 0.0193 | 0.2814 | 0.5464 |
| 12000 | 0.0001 | 0.0016 | 0.0366 | 0.0281 | 0.4351 |

`baseline_rollout_K.gif`: real game on the left, model on the right.
