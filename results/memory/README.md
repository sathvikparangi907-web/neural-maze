# Memory experiment

## Part A: why does the model get lost?

The context-noise model (play-time level 0.1) on the 100 drift episodes, first 200 frames.
`python -m eval.ambiguity checkpoints/edm_noise/last.pt:0.1` makes the numbers.

- **Lost**: the first of at least 5 frames in a row in the wrong place. All 100 episodes got
  lost, typically (median) at frame 28.
- **Ambiguous**: the 4 past frames, with the actions between them, also fit a place more than
  0.5 cells or 15 degrees from the best one just as well.

| 4 past frames ambiguous | Just before getting lost | Earlier, same episodes | Difference [95% interval] |
|---|---|---|---|
| as the model saw them | 79% | 60% | +18.5 points [+11.4, +25.8] |
| the real frames | 59% | 55% | +4.2 points [-4.7, +12.9] |

Of all real frames, 39% are ambiguous. The first version of this measure counted distance from
the truth instead of from the best fit. That was unfair to a model that is already a little off,
and gave 88% against 64%.

Fresh starts from real frames, so no errors have added up yet (786 ambiguous and 1,214 clear):

| In the wrong place after | Ambiguous start | Clear start |
|---|---|---|
| 1 frame | 0.6% | 0.3% |
| 5 frames | 12.6% | 4.2% |
| 10 frames | 27.2% | 11.2% |
| 20 frames | 45.5% | 25.3% |

So missing memory plays a part, and so do small errors: clear starts get lost too. The real
frames before the 100 losses were clear 41 times, ambiguous with a clear view earlier in the last
64 frames 31 times, and ambiguous with no clear view at all 28 times. Longer memory can help most
in the 31, and not in the 28.

## Part B: two models with longer memory

Both start from the diffusion model at step 100,000 and train to 150,000 with context noise, like
the context-noise model they are compared with. New inputs start with no effect.

- `memory_frames`: past frames t, t-1, t-2, t-3, t-8, t-16, t-32 and t-64.
- `memory_actions`: the same frames and the last 64 actions.

Every model starts from the same 4 real frames. Missing history is the first frame repeated, with
action "none".

Checks before training: both give the same output as the trained diffusion model at the start.
After 10,000 steps from scratch on 1,000 samples, their error is 12.5x (`memory_frames`) and 14.6x
(`memory_actions`) lower than copying the last frame.

### How success will be judged (written before training)

- **Main score**: average right place over 500 frames on the 100 drift episodes, compared with the
  context-noise model (12.4%). It counts as better if the 95% interval of the difference, over
  episodes, is above 0.
- **Also reported**: the typical (median) frame where each model first gets lost, as defined in
  part A (28 for the context-noise model).
- Play-time context noise is 0.1 for all of them, with 3 sampling steps. Nothing is tuned on the
  drift episodes.

### Results: longer memory did not help

Neither model passed the rule above. Both reached 150,000 steps.
`python -m eval.metrics` and `python -m eval.restarts` make the numbers.

100 drift episodes, 500 frames, averages:

| | PSNR (dB) | LPIPS | Valid view | Right place | First lost (median frame) |
|---|---|---|---|---|---|
| baseline | 15.1 | 0.443 | 49.2% | 11.6% | 28.5 |
| diffusion | 14.8 | 0.442 | 84.8% | 12.1% | 26 |
| extra training | 14.9 | 0.442 | 86.2% | 10.9% | 25 |
| context noise | 15.1 | 0.440 | 88.8% | 12.4% | 28 |
| Model 1: `memory_frames` | 14.9 | 0.456 | 91.2% | 11.7% | 27 |
| Model 2: `memory_actions` | 15.0 | 0.444 | 91.0% | 11.7% | 27 |

| At frame | Valid: 10 | 50 | 100 | 500 | Right place: 10 | 50 | 100 | 500 |
|---|---|---|---|---|---|---|---|---|
| baseline | 92% | 53% | 56% | 44% | 85% | 32% | 18% | 0% |
| diffusion | 90% | 84% | 85% | 81% | 84% | 29% | 13% | 4% |
| extra training | 92% | 88% | 83% | 87% | 84% | 25% | 19% | 4% |
| context noise | 92% | 87% | 87% | 89% | 85% | 29% | 20% | 5% |
| Model 1 | 92% | 96% | 92% | 91% | 82% | 26% | 18% | 4% |
| Model 2 | 92% | 91% | 92% | 92% | 84% | 26% | 13% | 2% |

| Difference [95% interval] | Right place (points) | Valid view (points) |
|---|---|---|
| Model 1 - context noise | -0.7 [-3.1, +1.4] | +2.3 [-0.2, +4.7] |
| Model 2 - context noise | -0.7 [-3.1, +1.6] | +2.1 [-0.1, +4.4] |
| Model 2 - Model 1 | 0.0 [-1.6, +1.7] | -0.2 [-2.1, +2.0] |

Fresh starts from the same 2,000 real points as in part A, now with the real past frames and
actions up to 64 steps back. In the wrong place:

| | Ambiguous, after 10 frames | after 20 | Clear, after 10 | after 20 |
|---|---|---|---|---|
| context noise | 27.2% | 45.5% | 11.2% | 25.3% |
| Model 1 | 27.0% | 44.1% | 10.1% | 24.6% |
| Model 2 | 27.9% | 44.7% | 10.0% | 25.2% |

For ambiguous starts after 10 frames, Model 1 differs by -0.3 points [-3.3, +2.9] and Model 2 by
+0.6 [-2.4, +3.7]. Even the 538 ambiguous starts with a clear view during the last 64 frames got
no better (28.1%, 28.8% and 29.4%). So the memory was there but did not help to find the way.

What is left: about 80% of the scored frames of both models are valid views of the wrong place, and
9% are bad pictures. Clear starts get lost too, so small errors that add up are a problem of their
own. One training run per model, and 50,000 steps may be too few to learn to use the new inputs.

Plot of all 6 models: `all_models.png`. GIFs (real game, context noise, Model 1, Model 2; 100
frames): `rollout_0.gif`, `rollout_5000.gif`, `rollout_12000.gif`.
