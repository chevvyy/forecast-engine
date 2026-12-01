# Leaderboard

Evaluation version 3: 167 finished runs. All versions: 2451 runs recorded, 1065 failed, 1210 finished under other versions (not comparable, not shown). 9 int8 measurements of finished runs (quantize jobs) are not runs and are not ranked.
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
| mid | 20261130-r1-v3-mid-prune30-n2-s12 | +0.0054 | +0.0016 | +0.0091 | gbdt / gbdt | 0.023 | 63,454 | 264 | 0.213 | 1.27 |
| large | 20261130-093157-pc-5070ti-113e | +0.0077 | +0.0030 | +0.0124 | gbdt / gbdt | 0.003 | 2,450,718 | 9593 | 1.746 | 6.348 |

## int8 versions of finished runs (measured, not ranked)

A quantize job trains nothing: it quantises a finished run's fold models to int8 and scores
them on the same validation rows, against the same baselines, next to the float models. 'Holds'
= the score fell by no more than the tier's limit, which was fixed before the first measurement
(nano and mid 0.002, large 0.001). File size is the ONNX file; forecast time is one forecast on
one CPU thread of the machine that measured (a desktop CPU, not a phone). None of these is a
run: no champion, holder, parent or teacher is ever an int8 file.

| Tier | Parent run | Method | Float score | int8 score | Change | Return loss | Vol loss | Holds | File KB (float -> int8) | Forecast ms (float -> int8) | Buys |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261130-000127-pc-5070ti-bd2c (champion) | dynamic | +0.0075 | +0.0070 | -0.0005 | +0.04% | +0.05% | yes | 92 -> 59 (-36%) | 0.107 -> 0.603 (+464%) | smaller file |
| nano | 20261130-000127-pc-5070ti-bd2c (champion) | static | +0.0075 | +0.0068 | -0.0008 | +0.04% | +0.11% | yes | 92 -> 71 (-23%) | 0.108 -> 0.165 (+53%) | smaller file |
| nano | 20261130-w2-v3-nano-narrow16-r7-s12 | static | +0.0032 | +0.0028 | -0.0004 | +0.05% | +0.04% | yes | 42 -> 54 (+29%) | 0.078 -> 0.132 (+69%) | nothing |
| mid | 20261130-r1-v3-mid-prune30-n2-s12 (champion) | static | +0.0054 | +0.0051 | -0.0003 | -0.01% | +0.07% | yes | 264 -> 121 (-54%) | 0.203 -> 0.274 (+35%) | smaller file |
| large | 20261130-093157-pc-5070ti-113e (champion) | static | +0.0077 | +0.0072 | -0.0006 | +0.02% | +0.09% | yes | 9593 -> 2565 (-73%) | 1.498 -> 1.493 (-0%) | smaller file, faster forecast |
| large | 20261130-w7-v3-large-narrow256-n4-s12 | static | +0.0039 | +0.0037 | -0.0002 | +0.01% | +0.04% | yes | 4354 -> 1216 (-72%) | 1.033 -> 0.860 (-17%) | smaller file, faster forecast |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261130-000127-pc-5070ti-bd2c | +0.0075 | +0.0051 | +0.0099 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261130-000645-pc-5070ti-0292 | +0.0073 | +0.0047 | +0.0100 | gbdt / gbdt | 0.000 | 19,454 | 92 | 0.163 | 0.651 |
| nano | 20261130-u5-v3-nano-third-round-prune50-bd2c-s12 | +0.0072 | +0.0054 | +0.0090 | gbdt / gbdt | 0.004 | 19,454 | 92 | 0.125 | 0.651 |
| nano | 20261130-000947-pc-5070ti-e2c5 | +0.0069 | +0.0046 | +0.0092 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261201-060053-pc-5070ti-d3b2 | +0.0067 | +0.0049 | +0.0085 | gbdt / gbdt | 0.005 | 19,454 | 92 | 0.127 | 0.652 |
| nano | 20261129-n5-v3-nano-distil-n1-s11 | +0.0056 | +0.0035 | +0.0078 | gbdt / gbdt | 0.006 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261130-u4-v3-nano-finetune-cc88-s12 | +0.0051 | +0.0011 | +0.0092 | gbdt / gbdt | 0.080 | 19,454 | 92 | 0.116 | 0.651 |
| nano | 20261201-074040-pc-5070ti-6d84 | +0.0050 | +0.0066 | +0.0034 | gbdt / gbdt | 0.035 | 19,454 | 92 | 0.158 | 0.652 |
| nano | 20261201-z8-v3-nano-distil-n2-s12 | +0.0050 | +0.0022 | +0.0078 | gbdt / gbdt | 0.079 | 19,454 | 92 | 0.119 | 0.651 |
| nano | 20261130-q1-v3-nano-holder-s12 | +0.0050 | +0.0021 | +0.0078 | gbdt / gbdt | 0.017 | 19,454 | 92 | 0.303 | 0.653 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261130-r1-v3-mid-prune30-n2-s12 | +0.0054 | +0.0016 | +0.0091 | gbdt / gbdt | 0.023 | 63,454 | 264 | 0.213 | 1.27 |
| mid | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | +0.0008 | +0.0091 | gbdt / gbdt | 0.039 | 63,454 | 264 | 0.277 | 1.269 |
| mid | 20261130-092129-pc-5070ti-eed1 | +0.0049 | +0.0014 | +0.0084 | gbdt / gbdt | 0.028 | 63,454 | 264 | 0.208 | 1.27 |
| mid | 20261130-235838-pc-5070ti-71eb | +0.0047 | +0.0025 | +0.0068 | gbdt / gbdt | 0.026 | 63,454 | 264 | 0.241 | 1.086 |
| mid | 20261130-092806-pc-5070ti-e48d | +0.0045 | +0.0007 | +0.0084 | gbdt / gbdt | 0.055 | 63,454 | 264 | 0.273 | 1.27 |
| mid | 20261130-t4-v3-mid-prune30-r6-s12 | +0.0043 | +0.0010 | +0.0076 | gbdt / gbdt | 0.031 | 63,454 | 264 | 0.233 | 1.267 |
| mid | 20261130-201234-pc-5070ti-5661 | +0.0043 | +0.0007 | +0.0079 | gbdt / gbdt | 0.124 | 118,558 | 489 | 0.518 | 2.159 |
| mid | 20261130-r2-v3-mid-prune30-q2-s12 | +0.0041 | +0.0001 | +0.0082 | gbdt / gbdt | 0.069 | 63,454 | 264 | 0.21 | 1.27 |
| mid | 20261130-r3-v3-mid-prune50-n2-s12 | +0.0040 | +0.0007 | +0.0074 | gbdt / gbdt | 0.090 | 63,454 | 264 | 0.258 | 1.27 |
| mid | 20261201-y6-v3-mid-distil-d48-s15 | +0.0040 | -0.0006 | +0.0086 | gbdt / gbdt | 0.166 | 38,382 | 166 | 0.162 | 0.991 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261130-093157-pc-5070ti-113e | +0.0077 | +0.0030 | +0.0124 | gbdt / gbdt | 0.003 | 2,450,718 | 9593 | 1.746 | 6.348 |
| large | 20261201-y5-v3-large-prune30-x8-s12 | +0.0072 | +0.0026 | +0.0118 | gbdt / gbdt | 0.014 | 1,109,534 | 4354 | 0.973 | 3.783 |
| large | 20261201-z7-v3-large-prune30-y2-s12 | +0.0070 | +0.0024 | +0.0116 | gbdt / gbdt | 0.015 | 1,109,534 | 4354 | 0.953 | 3.783 |
| large | 20261201-144659-pc-5070ti-653d | +0.0068 | +0.0019 | +0.0118 | gbdt / gbdt | 0.011 | 2,450,718 | 9593 | 1.695 | 2.011 |
| large | 20261130-r4-v3-large-prune30-1180-s12 | +0.0066 | +0.0020 | +0.0112 | gbdt / gbdt | 0.033 | 2,450,718 | 9593 | 1.687 | 6.348 |
| large | 20261130-t2-v3-large-prune30-q4-s12 | +0.0065 | +0.0017 | +0.0113 | gbdt / gbdt | 0.035 | 2,450,718 | 9593 | 1.846 | 6.347 |
| large | 20261130-144444-pc-5070ti-4a56 | +0.0065 | +0.0011 | +0.0119 | gbdt / gbdt | 0.028 | 2,450,718 | 9593 | 1.733 | 2.011 |
| large | 20261201-y2-v3-large-distil-d256-s16 | +0.0062 | +0.0018 | +0.0107 | gbdt / gbdt | 0.023 | 1,109,534 | 4354 | 0.923 | 3.779 |
| large | 20261130-100246-pc-5070ti-9f95 | +0.0062 | +0.0007 | +0.0117 | gbdt / gbdt | 0.043 | 2,450,718 | 9593 | 1.716 | 6.348 |
| large | 20261201-081559-pc-5070ti-9944 | +0.0059 | +0.0016 | +0.0103 | gbdt / gbdt | 0.042 | 2,450,718 | 9593 | 1.724 | 2.01 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0073 | 0.0003 | 3 | +0.0069 | +0.0075 | +0.0048 | +0.0097 | 20261130-000127-pc-5070ti-bd2c | prune 0.3 of 20261129-n5-v3-nano-distil-n1-s11 |
| +0.0050 | 0.0000 | 2 | +0.0050 | +0.0050 | +0.0044 | +0.0056 | 20261201-074040-pc-5070ti-6d84 | distilled from 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0040 | 0.0017 | 5 | +0.0016 | +0.0056 | +0.0008 | +0.0071 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0022 | 0.0015 | 4 | +0.0013 | +0.0045 | -0.0012 | +0.0057 | 20261130-w4-v3-nano-distil-d16-s12 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| -0.0006 | 0.0013 | 2 | -0.0015 | +0.0003 | -0.0029 | +0.0016 | 20261130-074233-pc-5070ti-f7ed | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| -0.0010 | 0.0013 | 2 | -0.0019 | -0.0001 | -0.0033 | +0.0014 | 20261201-120457-pc-5070ti-ee0d | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| -0.0059 | 0.0023 | 2 | -0.0075 | -0.0042 | -0.0074 | -0.0044 | 20261201-143151-pc-5070ti-5a67 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0049 | 0.0004 | 3 | +0.0045 | +0.0054 | +0.0012 | +0.0086 | 20261130-r1-v3-mid-prune30-n2-s12 | prune 0.3 of 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0028 | 0.0010 | 5 | +0.0017 | +0.0040 | -0.0014 | +0.0069 | 20261201-y6-v3-mid-distil-d48-s15 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0021 | 0.0019 | 6 | +0.0000 | +0.0049 | -0.0018 | +0.0059 | 20261129-n2-v3-mid-born-again-k25-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0018 | 0.0000 | 2 | +0.0018 | +0.0019 | +0.0002 | +0.0034 | 20261130-224440-pc-5070ti-b374 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0015 | 0.0021 | 2 | +0.0000 | +0.0029 | -0.0005 | +0.0035 | 20261130-141917-pc-5070ti-52a7 | distilled from 20261129-220744-pc-5070ti-1180 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0069 | 0.0008 | 3 | +0.0062 | +0.0077 | +0.0019 | +0.0118 | 20261130-093157-pc-5070ti-113e | prune 0.3 of 20261129-220744-pc-5070ti-1180 |
| +0.0062 | 0.0004 | 2 | +0.0059 | +0.0065 | +0.0013 | +0.0111 | 20261130-144444-pc-5070ti-4a56 | prune 0.3 of 20261129-220744-pc-5070ti-1180 |
| +0.0055 | 0.0005 | 5 | +0.0050 | +0.0062 | +0.0020 | +0.0091 | 20261201-y2-v3-large-distil-d256-s16 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0054 | 0.0003 | 2 | +0.0052 | +0.0056 | +0.0004 | +0.0104 | 20261201-074839-pc-5070ti-4314 | prune 0.5 of 20261129-220744-pc-5070ti-1180 |
| +0.0047 | 0.0009 | 3 | +0.0037 | +0.0056 | -0.0011 | +0.0106 | 20261201-022250-pc-5070ti-a79f | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0046 | 0.0004 | 3 | +0.0042 | +0.0049 | +0.0010 | +0.0083 | 20261201-z6-v3-large-distil-d192-s14 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0042 | 0.0008 | 5 | +0.0033 | +0.0053 | -0.0010 | +0.0094 | 20261129-220744-pc-5070ti-1180 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0034 | 0.0007 | 2 | +0.0028 | +0.0039 | -0.0003 | +0.0071 | 20261201-035651-pc-5070ti-d910 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0015 | 0.0005 | 3 | +0.0011 | +0.0021 | +0.0023 | +0.0008 | 20261130-231137-pc-5070ti-e9cb | prune 0.7 of 20261129-220744-pc-5070ti-1180 |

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
| nano | +0.0040 | +0.0040 | 0.0017 | 5 | 5 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0016 | 0.0020 | 20261130-000127-pc-5070ti-bd2c (+0.0056; mean +0.0073 over 3) |
| mid | +0.0021 | +0.0021 | 0.0019 | 6 | 6 | 20261129-n2-v3-mid-born-again-k25-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0015 | 0.0017 | 20261130-r1-v3-mid-prune30-n2-s12 (+0.0021; mean +0.0049 over 3), 20261201-y6-v3-mid-distil-d48-s15 (+0.0028 over 5) |
| large | +0.0057 | +0.0069 | 0.0008 | 3 | 1 | 20261130-093157-pc-5070ti-113e | prune 0.3 of 20261129-220744-pc-5070ti-1180 | 0.0007 | 0.0019 | - |
