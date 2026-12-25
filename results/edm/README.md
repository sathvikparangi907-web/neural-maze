# 10M diffusion model, no context noise

10.6M parameters, 100,000 steps, batch 64 (`configs/edm.yaml`), EMA weights, Euler sampler from noise level 80.
Checkpoint (not in git): `checkpoints/edm/final.pt`. Errors are mean squared error on [-1, 1] pixels.

## One step, validation set, 16 sampling steps (`python -m eval.single_step`)

| Action | Samples | Copying the last frame | Baseline | Diffusion | Diffusion vs copying |
|---|---|---|---|---|---|
| none | 2,082 | 0 | 0.000030 | 0.000044 | copying is perfect: nothing moves |
| forward | 8,844 | 0.012549 | 0.001268 | 0.003007 | 4x better |
| back | 2,286 | 0.009314 | 0.002136 | 0.004752 | 2x better |
| left | 6,501 | 0.019353 | 0.000877 | 0.001851 | 10x better |
| right | 7,326 | 0.019475 | 0.000874 | 0.001949 | 10x better |

The error is about twice the baseline's. Part of this is expected: the baseline blends the
possible next frames, which keeps this error low, while diffusion picks one. This may not
explain the whole gap. `edm.png`: last frame, sample, real next frame.

## 100 frames on its own output (`python -m eval.replay --start K`)

| Start | Model | Frame 1 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| 0 | baseline | 0.0001 | 0.0243 | 0.0718 | 0.0127 | 0.1056 |
| 0 | diffusion | 0.0001 | 0.1113 | 0.6031 | 0.1160 | 0.1568 |
| 5000 | baseline | 0.0004 | 0.0040 | 0.0193 | 0.2814 | 0.5464 |
| 5000 | diffusion | 0.0004 | 0.0071 | 0.0698 | 0.3392 | 0.7075 |
| 12000 | baseline | 0.0001 | 0.0016 | 0.0366 | 0.0281 | 0.4351 |
| 12000 | diffusion | 0.0001 | 0.0033 | 0.1025 | 0.2350 | 0.4090 |

Diffusion frames stay sharp, but often show the wrong part of the maze. Baseline walls bend
and melt. Three rollouts are too few to say which model drifts less.
`edm_rollout_K.gif`: real game on the left, model on the right.

## Sampling steps (error on 1,000 validation samples; copying 0.01590, baseline 0.00118)

| Start noise | 1 step | 2 | 3 | 4 | 16 |
|---|---|---|---|---|---|
| 80 | 0.00241 | 0.00221 | 0.00194 | 0.00196 | 0.00237 |
| 5 | 0.00198 | 0.00195 | 0.00212 | 0.00225 | 0.00288 |
