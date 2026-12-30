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
