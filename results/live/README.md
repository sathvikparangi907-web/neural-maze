# Live game and smooth movement

`python play_neural.py` runs the real game and the AI game side by side. Measured in the game loop
on the RTX 4050, plugged in: 20 steps per second for all three models. In 20 walks into the exit,
the AI's picture turned pink all 20 times (each model).

## Smooth movement

How often the AI's own view changes the way the keys say it should. Two of its pictures, 10 steps
apart, are compared: every place that fits the first is moved along with the 10 keys, and the second
must fit where that leads, within 0.2 cells and 6 degrees. Both pictures must be valid views. The
true position is not used, so a lost model can still move smoothly. `python -m eval.smooth`

The allowed error was chosen on 40 real validation episodes. 100 drift episodes:

| | Smooth movement | Broken picture | Wrong move | Right place |
|---|---|---|---|---|
| real frames | 97.2% | 1.6% | 1.2% | 99.9% |
| real frames, opposite keys | 11.5% | 1.6% | 86.9% | |
| real frames, never moving | 35.2% | 1.0% | 63.8% | |
| real frames, places mixed | 1.3% | 1.6% | 97.0% | |
| baseline | 37.8% | 58.7% | 3.5% | 11.6% |
| diffusion | 71.4% | 21.5% | 7.1% | 12.1% |
| extra training | 72.7% | 19.9% | 7.3% | 10.9% |
| context noise | 75.9% | 15.9% | 8.2% | 12.4% |
| Model 1: 8 frames | 79.5% | 13.2% | 7.3% | 11.7% |
| Model 2: 8 frames + keys | 79.6% | 13.7% | 6.8% | 11.7% |

A frozen picture still gets 35%, because some moves change nothing (no key, or a wall in the way).

Minus context noise: Model 1 +3.7 points [+0.2, +7.1], Model 2 +3.7 [+0.3, +7.0]. This score was
made after the memory results were known, and the intervals only just miss 0, so it is a hint and
not proof. It does not change the verdict in `results/memory`.
