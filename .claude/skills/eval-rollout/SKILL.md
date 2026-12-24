---
name: eval-rollout
description: Run rollout metrics and logic tests on a model checkpoint and append the results to a CSV. Use to compare checkpoints or measure whether a change reduced drift.
argument-hint: <checkpoint path>
disable-model-invocation: true
---
1. Load the checkpoint given as the argument, using its EMA weights and the
   config saved with it. Use the test split only and seed 0, so every checkpoint
   is scored on the same episodes and start poses.
2. Run eval/metrics.py: 100 test episodes x 500 frames, PSNR and LPIPS per frame
   index, real vs neural with the same actions. Save the full curves to
   outputs/eval/<checkpoint name>_curves.csv.
3. Run eval/logic_tests.py: 360 spin, U-turn and back, wall collision, landmark
   colour, exit (passes if the all-pink frame appears, not if the game resets);
   20 start poses each. Do not change the pass thresholds: results
   are only comparable while they stay fixed.
4. Append one row to outputs/eval/results.csv (create it with a header if
   missing; never edit or delete existing rows). Columns: date, git_commit,
   checkpoint, sampling_steps, ctx_noise_level, psnr_100, psnr_500, lpips_100,
   lpips_500, spin, uturn, collision, landmark, exit. The last five are pass
   rates from 0 to 1; psnr_N and lpips_N are the mean at frame index N. Leave a
   cell blank if its test did not run; never estimate it.
5. Save side-by-side GIFs (real | neural | difference) of 3 test episodes with
   eval/replay.py to outputs/eval/, and look at frames from them.
6. Report: this row next to the previous one, what got better or worse, roughly
   which frame each GIF starts to go wrong, and the worst failure to fix next.
   Corridors changing after a U-turn is expected with 4 context frames.

If one of the eval scripts does not exist yet, say which and stop; do not write
a replacement inside this skill.
