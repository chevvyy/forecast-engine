# Leaderboard

Evaluation version 3: 23 finished runs. All versions: 2275 runs recorded, 1065 failed, 1187 finished under other versions (not comparable, not shown).
Skill = 1 - model pinball / best-baseline pinball on purged walk-forward validation folds.
Positive means better than the baseline. The final holdout is not used here.
'Baselines' names the return / volatility baseline that had the lowest loss and that the run
is therefore scored against (candidates are fixed per evaluation version: see the note on
versions in loop/PLANNER.md).
Every run in this table was selected on the same validation folds, so the best score is
biased upward by the number of runs tried; only the final holdout settles it.

## Champions

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261130-000127-pc-5070ti-bd2c | +0.0075 | +0.0051 | +0.0099 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.157 | 0.651 |
| mid | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | +0.0008 | +0.0091 | gbdt / gbdt | 0.039 | 63,454 | 264 | 0.277 | 1.269 |
| large | 20261129-220744-pc-5070ti-1180 | +0.0053 | +0.0003 | +0.0104 | gbdt / gbdt | 0.093 | 2,450,718 | 9593 | 1.737 | 6.339 |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261130-000127-pc-5070ti-bd2c | +0.0075 | +0.0051 | +0.0099 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261130-000645-pc-5070ti-0292 | +0.0073 | +0.0047 | +0.0100 | gbdt / gbdt | 0.000 | 19,454 | 92 | 0.163 | 0.651 |
| nano | 20261130-000947-pc-5070ti-e2c5 | +0.0069 | +0.0046 | +0.0092 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261129-n5-v3-nano-distil-n1-s11 | +0.0056 | +0.0035 | +0.0078 | gbdt / gbdt | 0.006 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261130-030232-pc-5070ti-fee5 | +0.0039 | +0.0015 | +0.0062 | gbdt / gbdt | 0.105 | 19,454 | 92 | 0.159 | 0.652 |
| nano | 20261130-020754-pc-5070ti-3cf8 | +0.0033 | -0.0009 | +0.0076 | gbdt / gbdt | 0.354 | 19,454 | 92 | 0.207 | 0.655 |
| nano | 20261130-024200-pc-5070ti-388d | +0.0031 | -0.0016 | +0.0078 | gbdt / gbdt | 0.417 | 19,454 | 92 | 0.214 | 0.655 |
| nano | 20261129-225048-pc-5070ti-cc88 | +0.0029 | -0.0012 | +0.0071 | gbdt / gbdt | 0.383 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261130-022023-pc-5070ti-7b18 | +0.0028 | -0.0005 | +0.0061 | gbdt / gbdt | 0.332 | 19,454 | 92 | 0.188 | 0.654 |
| nano | 20261129-220333-pc-5070ti-72f0 | +0.0016 | -0.0025 | +0.0056 | gbdt / gbdt | 0.808 | 19,454 | 92 | 0.151 | 0.651 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | +0.0008 | +0.0091 | gbdt / gbdt | 0.039 | 63,454 | 264 | 0.277 | 1.269 |
| mid | 20261129-n3-v3-mid-born-again-k15-s11 | +0.0030 | -0.0014 | +0.0074 | gbdt / gbdt | 0.386 | 61,534 | 256 | 0.243 | 1.269 |
| mid | 20261129-234301-pc-5070ti-c243 | +0.0018 | -0.0002 | +0.0038 | gbdt / gbdt | 0.510 | 225,182 | 896 | 0.5 | 2.457 |
| mid | 20261129-233641-pc-5070ti-d60d | +0.0016 | -0.0021 | +0.0054 | gbdt / gbdt | 0.723 | 63,454 | 264 | 0.209 | 1.269 |
| mid | 20261129-215114-pc-5070ti-e5ee | +0.0000 | -0.0038 | +0.0039 | gbdt / gbdt | 0.679 | 63,454 | 264 | 0.224 | 1.269 |
| mid | 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | -0.0039 | -0.0049 | -0.0030 | gbdt / gbdt | 0.039 | 60,382 | 252 | 0.18 | 1.171 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261129-220744-pc-5070ti-1180 | +0.0053 | +0.0003 | +0.0104 | gbdt / gbdt | 0.093 | 2,450,718 | 9593 | 1.737 | 6.339 |
| large | 20261129-n4-v3-large-distil-n3-s11 | +0.0046 | -0.0003 | +0.0095 | gbdt / gbdt | 0.119 | 2,450,718 | 9593 | 1.722 | 6.339 |
| large | 20261129-225506-pc-5070ti-fc25 | +0.0035 | -0.0020 | +0.0090 | gbdt / gbdt | 0.352 | 2,450,718 | 9593 | 1.758 | 6.339 |
| large | 20261130-031017-pc-5070ti-5e23 | -0.0056 | +0.0013 | -0.0125 | gbdt / gbdt | 0.146 | 2,450,718 | 9593 | 2.203 | 2.01 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0073 | 0.0003 | 3 | +0.0069 | +0.0075 | +0.0048 | +0.0097 | 20261130-000127-pc-5070ti-bd2c | prune 0.3 of 20261129-n5-v3-nano-distil-n1-s11 |
| +0.0034 | 0.0021 | 3 | +0.0016 | +0.0056 | -0.0001 | +0.0068 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0022 | 0.0025 | 3 | +0.0000 | +0.0049 | -0.0017 | +0.0061 | 20261129-n2-v3-mid-born-again-k25-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0045 | 0.0009 | 3 | +0.0035 | +0.0053 | -0.0007 | +0.0096 | 20261129-220744-pc-5070ti-1180 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |

## Tier holders after seed noise

The configuration that holds each tier when a newcomer needs 3 seeds and a value
above the holder's by more than 2 standard errors of the difference (noise = median seed
sd of the tier's confirmed configurations). Workers mutate, distil and prune from these, not
from the luckiest single run. 'Value' is the seed mean, except for a prune or finetune of one
parent run: its seeds share that run's weights, so the parent run's luck (its score minus its
own configuration's value) is taken off and it counts as 1 draw. 'Inside the margin' lists
confirmed configurations with a higher value that did not clear it: not shown to be better,
not shown to be worse.

| Tier | Value | Mean score | sd | Seeds | Draws | Best run | How it was made | Noise | Margin | Inside the margin |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | +0.0034 | +0.0034 | 0.0021 | 3 | 3 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0021 | 0.0034 | 20261130-000127-pc-5070ti-bd2c (+0.0050; mean +0.0073 over 3) |
| mid | +0.0022 | +0.0022 | 0.0025 | 3 | 3 | 20261129-n2-v3-mid-born-again-k25-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0025 | 0.0041 | - |
| large | +0.0045 | +0.0045 | 0.0009 | 3 | 3 | 20261129-220744-pc-5070ti-1180 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 | 0.0009 | 0.0015 | - |
