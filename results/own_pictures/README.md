# Training on the model's own pictures

Every model so far only saw real past frames in training, but sees its own pictures while playing.
Two runs carry on from Model 2 (`memory_actions`, step 150,000) for 25,000 steps:

- `own_pictures`: in three quarters of the steps the newest 1 to 8 past frames are made by the model
  itself, with the play settings (3 sampling steps, context noise 0.1). The keys and the target stay
  real. The other quarter are normal steps.
- `normal_more`: normal training, to compare with. It gets the same samples and the same training noise.

## Short trials (2,000 steps, before the real runs)

Fresh starts with the real past from 800 points of the validation episodes:

| | One-step validation loss | Wrong place after 5 steps | after 10 | after 20 | Broken pictures after 20 |
|---|---|---|---|---|---|
| Model 2, the start | 0.00216 | 8.2% | 15.0% | 32.9% | 8.6% |
| normal training | 0.00214 | 7.0% | 14.2% | 30.2% | 10.0% |
| own pictures, no limit | 0.00248 | 12.0% | 22.0% | 41.9% | 18.0% |
| own pictures, with the limit | 0.00228 | 7.4% | 15.1% | 32.6% | 8.8% |

The first version made the model worse (+7.0 points [+4.6, +9.5] after 10 steps). Once its pictures
show another place, the real next frame contradicts them, and the model learns to mix the two. So
`own_limit: 0.008` was added: a sample keeps its real frames if the newest own picture is further
than this (mean squared error) from the real one. It keeps 95% of the samples after 1 own picture
and 66% after 8. That removed the harm, but 2,000 steps show no gain yet: +0.1 points [-1.6, +1.9].

The success rule is in `LOG.md` (2027-01-01).

## Result: it did not pass

Both runs reached step 175,000. All models play with context noise 0.1 and 3 sampling steps.

| | Model 2 (before) | Comparison run | Own pictures | Own minus comparison [95% range] |
|---|---|---|---|---|
| **Right place** (main score) | 11.7% | 12.3% | 13.7% | **+1.4 [-0.6, +3.5]** |
| First lost frame (median) | 27 | 28 | 28.5 | +0.5 [-6, +5.5] |
| Valid view | 91.0% | 89.0% | 93.1% | +4.1 [+1.9, +6.5] |
| Smooth movement | 79.6% | 76.2% | 81.5% | +5.3 [+2.1, +8.5] |
| Circle: right place at the end | 6% | 3% | 9% | +6.0 [0.0, +12.0] |
| Circle: 2nd round like the real game | 7% | 5% | 7% | +2.6 [-0.8, +6.0] |
| Circle: 2nd round like its own 1st | 18% | 12% | 22% | +9.6 [+3.4, +15.8] |
| U-turn: right place after walking back | 17% | 27% | 21% | -6.0 [-17.0, +5.0] |
| U-turn: back at the start | 1% | 0% | 0% | 0.0 |
| U-turn: 2nd round like the real game | 5% | 4% | 5% | +0.8 [-1.4, +3.0] |
| U-turn: 2nd round like its own 1st | 20% | 22% | 24% | +2.2 [-3.3, +8.0] |
| One-step loss (lower is better) | 0.00216 | 0.00204 | 0.00223 | +0.00019 [+0.00016, +0.00023] |
| Walks into the exit that turn pink, at most 2 s late | 20 of 20 | 19 of 20 | 8 of 20 | -55.0 [-80.0, -30.0] |
| Circle and U-turn runs with a false exit | 3 of 200 | 6 of 200 | 14 of 200 | +4.0 [0.0, +8.0] |

The range of the main score includes 0, so by the rule in `LOG.md` own pictures are not better.
They do give fewer broken pictures and smoother movement, but the one-step loss is 9% higher and
the exit appears where there is none more often. These side scores do not change the verdict.
In the exit walks it often stays in front of the exit as if the dark pink side were a wall. So the
live game keeps the context-noise model (19 of 20 exits). The exit was checked after seeing the
false exits; it was not part of the plan.
There is one training run of each kind, so the ranges do not cover luck in the training itself.

Against the context-noise model: right place +1.3 [-1.1, +3.6], valid view +4.3 [+2.0, +6.6],
smooth movement +5.6 [+2.2, +9.1], false exits +4.0 [-0.5, +8.5].

### Does it use its older frames and keys now?

Still hardly. The swap test of `results/memory` (Part C), ambiguous starts / clear starts:

| Mean change of the next picture (0-255) | Model 2 | Comparison run | Own pictures |
|---|---|---|---|
| older frames swapped | 0.12 / 0.09 | 0.12 / 0.09 | 0.22 / 0.12 |
| older keys swapped | 0.09 / 0.09 | 0.11 / 0.11 | 0.12 / 0.12 |
| both swapped | 0.14 / 0.12 | 0.15 / 0.13 | 0.24 / 0.17 |
| *only other random numbers* | 0.65 / 0.86 | 0.61 / 0.83 | 0.86 / 1.07 |
| *4 newest frames swapped* | 58.75 / 51.78 | 58.77 / 51.81 | 58.67 / 51.69 |

With both swapped, ambiguous starts are in the wrong place after 10 steps a little more often:
+2.0 points [+0.2, +3.9] for own pictures and +2.4 [+0.4, +4.6] for the comparison run, so own
pictures did not add that.

`rollout_5000.gif`: real game, comparison run, own pictures (100 frames).

    python -m eval.metrics / eval.smooth / eval.memory_use / eval.logic_tests ... --tests circle u-turn
    python -m eval.single_step <Model 2> <comparison> <own pictures>
