# Logic tests

Does the AI game obey the rules of the maze? Each test has 20 start positions, chosen without
looking at any model. All models start from 4 real frames and get the same keys (play-time context
noise 0.1 for the last three, 3 sampling steps). `python -m eval.logic_tests` makes the numbers.

Numbers without % are how many of the 20 starts passed. One start is 5 points, so small
differences between the models mean nothing.

| | Real game | Frozen picture | Baseline | Diffusion | Extra training | Context noise | Model 1 | Model 2 |
|---|---|---|---|---|---|---|---|---|
| **Full circle** (80 turns): right place at the end | 20 | 20 | 0 | 0 | 1 | 3 | 4 | 3 |
| second circle: matches the real game | 100% | 14% | 2% | 3% | 10% | 8% | 10% | 10% |
| second circle: matches its own first circle | 100% | 100% | 2% | 15% | 21% | 23% | 23% | 30% |
| **U-turn**: right place after walking 2.4 cells and turning round | 20 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| right place after walking back | 20 | 0 | 4 | 0 | 0 | 3 | 1 | 0 |
| right place after turning round again | 20 | 20 | 0 | 0 | 0 | 1 | 0 | 0 |
| second round: matches the real game | 100% | 6% | 1% | 2% | 3% | 2% | 4% | 3% |
| second round: matches its own first round | 99% | 100% | 6% | 13% | 12% | 15% | 19% | 17% |
| **Wall**: stops at the wall | 20 | 0 | 20 | 19 | 19 | 19 | 19 | 20 |
| still there after pushing for 30 more steps | 20 | 0 | 18 | 19 | 16 | 17 | 15 | 18 |
| right place after then walking back 1.2 cells | 20 | 6 | 4 | 2 | 1 | 3 | 4 | 5 |
| **Wall colour**: same after standing still for 1 s | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| same after turning 90 degrees away and back | 20 | 20 | 17 | 16 | 15 | 17 | 19 | 19 |
| **Exit**: pink within 5 steps of the real game | 20 | 0 | 20 | 14 | 16 | 10 | 13 | 8 |
| pink at most 2 s late | 20 | 0 | 20 | 20 | 20 | 19 | 20 | 20 |
| pink where there is no exit (80 other runs) | 0 | 0 | 0 | 2 | 2 | 0 | 0 | 0 |
| **30 seconds** (the U-turn round 5 times, 600 steps): valid pictures | 99% | 100% | 37% | 86% | 88% | 90% | 91% | 92% |
| in the last 5 seconds | 99% | 100% | 25% | 87% | 91% | 92% | 93% | 94% |
| runs that were never broken for 1 s | 20 | 20 | 0 | 5 | 6 | 11 | 9 | 11 |
| right place | 100% | 6% | 7% | 7% | 7% | 8% | 9% | 7% |

- "Matches": both pictures are valid views and one place, within 0.5 cells and 15 degrees, fits
  both. Every 5th picture of a round is compared.
- A frozen picture matches itself 100% of the time, so the "own" score means nothing without the
  one against the real game.
- The "2 s late" row was added after the first run, which stopped 5 steps after the real game
  and could not tell "late" from "never".
- A picture filled by one wall fits many places, so the first two wall rows are easy to pass.
  Walking back shows whether the model still knows where it is.

`logic.png` shows the first start of every test. `python -m eval.how_lost` shows how the
context-noise model gets lost: its error usually grows for about 5 frames before it is lost.

## Circle and U-turn with 100 starts

20 starts turned out to be too few, so these two tests now use 100 (the table above is the first
run with 20). `python -m eval.logic_tests ... --tests circle u-turn`

| | Real game | Context noise | Model 2 |
|---|---|---|---|
| circle: right place at the end | 99 | 6 | 6 |
| second circle: matches the real game | 100% | 7% | 7% |
| second circle: matches its own first circle | 99% | 20% | 18% |
| U-turn: right place after walking back | 99 | 23 | 17 |
| U-turn: right place after turning round again | 100 | 2 | 1 |
| second round: matches the real game | 100% | 5% | 5% |
| second round: matches its own first round | 99% | 20% | 20% |
| 30 s: valid pictures | 99% | 91% | 91% |
| 30 s: runs that were never broken for 1 s | 100 | 52 | 56 |

No difference between the two models is clear of 0.
