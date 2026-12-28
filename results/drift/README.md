# Drift, part A: baseline and diffusion model

100 episodes recorded for this test only (`python -m data.drift_set`, seed 4242, 505 frames
each). Every model starts from 4 real frames, then plays 500 steps on its own output with the
recorded actions. Diffusion uses 3 sampling steps. `python -m eval.metrics` makes the numbers.

| Average over 500 frames | PSNR (dB) | LPIPS | Valid view | Median distance to closest real view | Right place |
|---|---|---|---|---|---|
| real frames | 60.0 (the cap) | 0.000 | 99% | 0.0008 | 99.9% |
| real frames of another episode | 11.5 | 0.558 | 99% | 0.0008 | 1.2% |
| baseline | 15.1 | 0.443 | 49% | 0.0084 | 11.6% |
| diffusion | 14.8 | 0.442 | 85% | 0.0009 | 12.1% |

| Right place at frame | 10 | 50 | 100 | 500 |
|---|---|---|---|---|
| baseline | 85% | 32% | 18% | 0% |
| diffusion | 84% | 29% | 13% | 4% |

Diffusion minus baseline, with 95% intervals over episodes: PSNR -0.26 [-0.89, +0.29],
LPIPS -0.001 [-0.024, +0.025], valid view +35.5 points [+31.2, +39.8], right place
+0.6 points [-1.8, +2.8]. Only the valid view differs for sure.

- **Valid view**: a frame is compared with 562,560 real views (positions 0.1 cells apart, 120
  directions). It is valid if the closest one is as close as for 99% of real frames.
- **Right place**: the closest view is within 0.5 cells and 15 degrees of the truth. Views that
  look the same count as ties, and the tie nearest to the truth is used.

Both scores were set and checked on validation frames (`python -m eval.views`):

| Frames | Valid view | Right place |
|---|---|---|
| real | 98.9% | 99.9% |
| real, from elsewhere | 98.9% | 2.8% |
| two real frames blended | 3.2% | 12.9% |
| real, with wavy walls | 35.8% | 93.6% |
| real, blurred | 97.9% | 99.9% |

The last row is a weak spot: the valid view score does not notice blur.
