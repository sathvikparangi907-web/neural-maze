---
name: kaggle-run
description: Prepare or update the Kaggle training notebook for a given experiment config.
argument-hint: <config path>
disable-model-invocation: true
---
Update notebooks/kaggle_train.ipynb so that it:
1. Clones the repo (main branch) and pip installs only missing packages.
2. Reads the dataset from /kaggle/input/neural-maze-data/.
3. Runs: python train.py --config <arg> --resume --ckpt-dir /kaggle/working/ckpt
4. Checkpoints (model, EMA, optimizer, step, config) every 30 minutes and on exit.
5. Logs to W&B with the run name taken from the config.
Then print the exact steps I need to do on the Kaggle website (attach dataset,
enable GPU, add W&B key as a Kaggle secret, upload last checkpoint to resume).
