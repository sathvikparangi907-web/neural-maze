---
name: overfit-test
description: Sanity-check a model by overfitting 1,000 training samples before any full training run. Use before training a new or changed model.
argument-hint: <config path>
disable-model-invocation: true
---
1. Load the config given as the argument; override: dataset limited to the first
   1,000 train samples, batch 32, no validation, run 10 minutes (laptop GPU).
2. Train with the normal train.py code path (do not write a separate loop).
3. Every 500 steps print the loss.
4. At the end save outputs/overfit_<model>.png: 8 rows of
   [last context frame | prediction | target]. For diffusion, sample with 16 steps.
5. Report: final loss, whether it dropped by at least 10x, and whether the
   predictions visibly match the targets. If not, list the 3 most likely causes
   (data scaling, action alignment, preconditioning) and check each in the code.
