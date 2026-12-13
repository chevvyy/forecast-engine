# Leaderboard

Evaluation version 3: 440 finished runs in 295 configurations. All versions: 2881 runs recorded, 1065 failed, 1360 finished under other versions (not comparable, not shown). 9 int8 measurements of finished runs (quantize jobs) are not runs and are not ranked. 7 ensemble measurements (ensemble jobs) are not runs and are not ranked. Since 2026-12-13T16:19+00:00: 15 finished, 0 measured, 0 failed (version 3).
Skill = 1 - model pinball / best-baseline pinball on purged walk-forward validation folds.
Positive means better than the baseline. The final holdout is not used here.
'Baselines' names the return / volatility baseline that had the lowest loss and that the run
is therefore scored against (candidates are fixed per evaluation version: see the note on
versions in loop/PLANNER.md).
Every run in this table was selected on the same validation folds, so the best score is
biased upward by the number of runs tried; only the final holdout settles it.

## Finished runs since 2026-12-13T16:19+00:00

By tier and by who wrote the job (the planner's queue or the worker's own proposals). 'Above the
holder' counts single runs above the value of the tier's holder ('Tier holders after seed noise'):
one run against a seed mean, so a run that is no better is above it about as often as not. A
description of the cycle: it ranks and promotes nothing.

| Tier | Origin | Runs | Mean score | Best score | Holder's value | Above the holder |
|---|---|---|---|---|---|---|
| nano | worker | 3 | +0.0029 | +0.0065 | +0.0037 | 2 |
| mid | worker | 8 | +0.0013 | +0.0047 | +0.0023 | 2 |
| large | worker | 4 | +0.0019 | +0.0040 | +0.0057 | 0 |

## Champions

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261201-b6-v3-nano-prune30-a7-s12 | +0.0077 | +0.0052 | +0.0103 | gbdt / gbdt | 0.002 | 19,454 | 92 | 0.158 | 0.652 |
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
| nano | 20261130-000127-pc-5070ti-bd2c | dynamic | +0.0075 | +0.0070 | -0.0005 | +0.04% | +0.05% | yes | 92 -> 59 (-36%) | 0.107 -> 0.603 (+464%) | smaller file |
| nano | 20261130-000127-pc-5070ti-bd2c | static | +0.0075 | +0.0068 | -0.0008 | +0.04% | +0.11% | yes | 92 -> 71 (-23%) | 0.108 -> 0.165 (+53%) | smaller file |
| nano | 20261130-w2-v3-nano-narrow16-r7-s12 | static | +0.0032 | +0.0028 | -0.0004 | +0.05% | +0.04% | yes | 42 -> 54 (+29%) | 0.078 -> 0.132 (+69%) | nothing |
| mid | 20261130-r1-v3-mid-prune30-n2-s12 (champion) | static | +0.0054 | +0.0051 | -0.0003 | -0.01% | +0.07% | yes | 264 -> 121 (-54%) | 0.203 -> 0.274 (+35%) | smaller file |
| large | 20261130-093157-pc-5070ti-113e (champion) | static | +0.0077 | +0.0072 | -0.0006 | +0.02% | +0.09% | yes | 9593 -> 2565 (-73%) | 1.498 -> 1.493 (-0%) | smaller file, faster forecast |
| large | 20261130-w7-v3-large-narrow256-n4-s12 | static | +0.0039 | +0.0037 | -0.0002 | +0.01% | +0.04% | yes | 4354 -> 1216 (-72%) | 1.033 -> 0.860 (-17%) | smaller file, faster forecast |

## Ensembles of finished runs (measured, not ranked)

An ensemble job trains nothing: fold by fold it averages the quantile forecasts of several
finished runs of this version and scores the average on the same validation rows, against the
same baselines. 'Mean member' is the members' own fold models scored alone on those rows: what
one run is expected to score. The gain over it is never negative (the pinball loss is convex),
so its sign says nothing. 'Helps' = the gain is at least the tier's limit, fixed before the
first measurement (nano and mid 0.002, large 0.001), and the ensemble is not below its best
member. Parameters and forecast time are sums over the members; 'Fits tier' is asked of the
sum. None of these is a run: no champion, holder, parent or teacher is ever an ensemble.

| Tier | Measurement | Members | Score | Return skill | Vol skill | Mean member | Gain | Against best member | Helps | Params | CPU ms | Fits tier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261201-a1-v3-nano-ensemble-holder-5 | 5 | +0.0055 | +0.0018 | +0.0093 | +0.0040 | +0.0016 | -0.0001 | no | 97,270 | 0.771 | yes |
| mid | 20261201-a2-v3-mid-ensemble-holder-6 | 6 | +0.0033 | -0.0010 | +0.0076 | +0.0021 | +0.0012 | -0.0016 | no | 380,724 | 1.535 | yes |
| large | 20261201-a3-v3-large-ensemble-d256-5 | 5 | +0.0071 | +0.0032 | +0.0110 | +0.0055 | +0.0016 | +0.0009 | yes | 5,547,670 | 4.824 | yes |
| large | 20261201-b1-v3-large-ensemble-prune30-y2-3 | 3 | +0.0075 | +0.0026 | +0.0125 | +0.0072 | +0.0004 | -0.0002 | no | 3,328,602 | 2.592 | yes |
| large | 20261201-b2-v3-large-ensemble-prune30-1180-3 | 3 | +0.0073 | +0.0022 | +0.0125 | +0.0069 | +0.0005 | -0.0004 | no | 7,352,154 | 5.180 | yes |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261201-b6-v3-nano-prune30-a7-s12 | +0.0077 | +0.0052 | +0.0103 | gbdt / gbdt | 0.002 | 19,454 | 92 | 0.158 | 0.652 |
| nano | 20261130-000127-pc-5070ti-bd2c | +0.0075 | +0.0051 | +0.0099 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261130-000645-pc-5070ti-0292 | +0.0073 | +0.0047 | +0.0100 | gbdt / gbdt | 0.000 | 19,454 | 92 | 0.163 | 0.651 |
| nano | 20261130-u5-v3-nano-third-round-prune50-bd2c-s12 | +0.0072 | +0.0054 | +0.0090 | gbdt / gbdt | 0.004 | 19,454 | 92 | 0.125 | 0.651 |
| nano | 20261201-211426-pc-5070ti-6825 | +0.0070 | +0.0043 | +0.0097 | gbdt / gbdt | 0.004 | 19,454 | 92 | 0.116 | 0.652 |
| nano | 20261130-000947-pc-5070ti-e2c5 | +0.0069 | +0.0046 | +0.0092 | gbdt / gbdt | 0.001 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261201-211842-pc-5070ti-8c26 | +0.0068 | +0.0040 | +0.0097 | gbdt / gbdt | 0.007 | 19,454 | 92 | 0.16 | 0.652 |
| nano | 20261201-060053-pc-5070ti-d3b2 | +0.0067 | +0.0049 | +0.0085 | gbdt / gbdt | 0.005 | 19,454 | 92 | 0.127 | 0.652 |
| nano | 20261203-213302-pc-5070ti-64d0 | +0.0065 | +0.0041 | +0.0088 | gbdt / gbdt | 0.013 | 19,454 | 92 | 0.112 | 0.652 |
| nano | 20261213-163428-pc-5070ti-4e98 | +0.0065 | +0.0034 | +0.0095 | gbdt / gbdt | 0.008 | 19,454 | 92 | 0.154 | 0.651 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261130-r1-v3-mid-prune30-n2-s12 | +0.0054 | +0.0016 | +0.0091 | gbdt / gbdt | 0.023 | 63,454 | 264 | 0.213 | 1.27 |
| mid | 20261205-r4-v3-mid-teacher-n2-s12 | +0.0053 | +0.0000 | +0.0105 | gbdt / gbdt | 0.085 | 63,454 | 264 | 0.28 | 1.269 |
| mid | 20261202-213744-pc-5070ti-9dc0 | +0.0052 | +0.0020 | +0.0084 | gbdt / gbdt | 0.011 | 63,454 | 264 | 0.277 | 1.269 |
| mid | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | +0.0008 | +0.0091 | gbdt / gbdt | 0.039 | 63,454 | 264 | 0.277 | 1.269 |
| mid | 20261130-092129-pc-5070ti-eed1 | +0.0049 | +0.0014 | +0.0084 | gbdt / gbdt | 0.028 | 63,454 | 264 | 0.208 | 1.27 |
| mid | 20261203-185552-pc-5070ti-e0e2 | +0.0049 | +0.0015 | +0.0082 | gbdt / gbdt | 0.053 | 43,678 | 187 | 0.29 | 0.973 |
| mid | 20261213-184636-pc-5070ti-d642 | +0.0047 | +0.0019 | +0.0075 | gbdt / gbdt | 0.078 | 63,454 | 264 | 0.275 | 1.087 |
| mid | 20261130-235838-pc-5070ti-71eb | +0.0047 | +0.0025 | +0.0068 | gbdt / gbdt | 0.026 | 63,454 | 264 | 0.241 | 1.086 |
| mid | 20261130-092806-pc-5070ti-e48d | +0.0045 | +0.0007 | +0.0084 | gbdt / gbdt | 0.055 | 63,454 | 264 | 0.273 | 1.27 |
| mid | 20261202-i1-v3-mid-drop03-s11 | +0.0044 | -0.0005 | +0.0094 | gbdt / gbdt | 0.098 | 63,454 | 264 | 0.23 | 1.269 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261130-093157-pc-5070ti-113e | +0.0077 | +0.0030 | +0.0124 | gbdt / gbdt | 0.003 | 2,450,718 | 9593 | 1.746 | 6.348 |
| large | 20261201-a5-v3-large-prune30-y2-s13 | +0.0077 | +0.0026 | +0.0128 | gbdt / gbdt | 0.008 | 1,109,534 | 4354 | 0.978 | 3.783 |
| large | 20261201-y5-v3-large-prune30-x8-s12 | +0.0072 | +0.0026 | +0.0118 | gbdt / gbdt | 0.014 | 1,109,534 | 4354 | 0.973 | 3.783 |
| large | 20261203-k5-v3-large-prune30-j2-s12 | +0.0071 | +0.0036 | +0.0106 | gbdt / gbdt | 0.011 | 1,269,534 | 4979 | 0.998 | 4.178 |
| large | 20261203-234252-pc-5070ti-67ec | +0.0070 | +0.0025 | +0.0115 | gbdt / gbdt | 0.006 | 2,450,718 | 9593 | 1.482 | 2.011 |
| large | 20261201-z7-v3-large-prune30-y2-s12 | +0.0070 | +0.0024 | +0.0116 | gbdt / gbdt | 0.015 | 1,109,534 | 4354 | 0.953 | 3.783 |
| large | 20261202-100152-pc-5070ti-29a1 | +0.0069 | +0.0018 | +0.0120 | gbdt / gbdt | 0.009 | 2,450,718 | 9593 | 1.466 | 2.01 |
| large | 20261201-144659-pc-5070ti-653d | +0.0068 | +0.0019 | +0.0118 | gbdt / gbdt | 0.011 | 2,450,718 | 9593 | 1.695 | 2.011 |
| large | 20261202-d5-v3-large-prune30-y1-s12 | +0.0068 | +0.0032 | +0.0105 | gbdt / gbdt | 0.009 | 1,109,534 | 4354 | 0.825 | 3.784 |
| large | 20261201-a6-v3-large-prune30-y2-s14 | +0.0068 | +0.0020 | +0.0116 | gbdt / gbdt | 0.020 | 1,109,534 | 4354 | 0.979 | 3.783 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0073 | 0.0003 | 3 | +0.0069 | +0.0075 | +0.0048 | +0.0097 | 20261130-000127-pc-5070ti-bd2c | prune 0.3 of 20261129-n5-v3-nano-distil-n1-s11 |
| +0.0072 | 0.0005 | 3 | +0.0068 | +0.0077 | +0.0045 | +0.0099 | 20261201-b6-v3-nano-prune30-a7-s12 | prune 0.3 of 20261201-a7-v3-nano-distil-n2-s13 |
| +0.0062 | 0.0007 | 3 | +0.0053 | +0.0067 | +0.0042 | +0.0081 | 20261201-060053-pc-5070ti-d3b2 | prune 0.5 of 20261129-n5-v3-nano-distil-n1-s11 |
| +0.0056 | 0.0012 | 2 | +0.0048 | +0.0065 | +0.0037 | +0.0075 | 20261213-163428-pc-5070ti-4e98 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0046 | 0.0007 | 6 | +0.0036 | +0.0054 | +0.0030 | +0.0063 | 20261201-a7-v3-nano-distil-n2-s13 | distilled from 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0042 | 0.0002 | 2 | +0.0040 | +0.0044 | +0.0021 | +0.0063 | 20261205-120607-pc-5070ti-addc | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0037 | 0.0017 | 7 | +0.0016 | +0.0056 | +0.0002 | +0.0073 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0035 | 0.0004 | 2 | +0.0032 | +0.0038 | +0.0007 | +0.0064 | 20261202-093055-pc-5070ti-13d5 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0033 | 0.0001 | 2 | +0.0032 | +0.0034 | +0.0008 | +0.0059 | 20261205-231901-pc-5070ti-e03a | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0033 | 0.0008 | 2 | +0.0027 | +0.0039 | +0.0014 | +0.0052 | 20261130-030232-pc-5070ti-fee5 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0049 | 0.0004 | 3 | +0.0045 | +0.0054 | +0.0012 | +0.0086 | 20261130-r1-v3-mid-prune30-n2-s12 | prune 0.3 of 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0040 | 0.0004 | 3 | +0.0037 | +0.0044 | +0.0008 | +0.0072 | 20261201-221338-pc-5070ti-3255 | prune 0.3 of 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0039 | 0.0019 | 2 | +0.0026 | +0.0053 | +0.0000 | +0.0078 | 20261205-r4-v3-mid-teacher-n2-s12 | distilled from 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0038 | 0.0008 | 3 | +0.0029 | +0.0043 | +0.0010 | +0.0066 | 20261202-121649-pc-5070ti-23d7 | prune 0.5 of 20261129-n2-v3-mid-born-again-k25-s11 |
| +0.0035 | 0.0015 | 5 | +0.0019 | +0.0052 | -0.0009 | +0.0080 | 20261202-213744-pc-5070ti-9dc0 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0035 | 0.0017 | 3 | +0.0015 | +0.0047 | -0.0004 | +0.0073 | 20261213-184636-pc-5070ti-d642 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0031 | 0.0016 | 3 | +0.0019 | +0.0049 | -0.0009 | +0.0071 | 20261203-185552-pc-5070ti-e0e2 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0028 | 0.0010 | 5 | +0.0017 | +0.0040 | -0.0014 | +0.0069 | 20261201-y6-v3-mid-distil-d48-s15 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0027 | 0.0006 | 3 | +0.0022 | +0.0033 | -0.0017 | +0.0072 | 20261205-102217-pc-5070ti-a880 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |
| +0.0027 | 0.0015 | 3 | +0.0009 | +0.0036 | +0.0003 | +0.0051 | 20261203-211647-pc-5070ti-66ed | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0072 | 0.0005 | 3 | +0.0068 | +0.0077 | +0.0023 | +0.0120 | 20261201-a5-v3-large-prune30-y2-s13 | prune 0.3 of 20261201-y2-v3-large-distil-d256-s16 |
| +0.0069 | 0.0008 | 3 | +0.0062 | +0.0077 | +0.0019 | +0.0118 | 20261130-093157-pc-5070ti-113e | prune 0.3 of 20261129-220744-pc-5070ti-1180 |
| +0.0067 | 0.0003 | 3 | +0.0063 | +0.0070 | +0.0019 | +0.0115 | 20261203-234252-pc-5070ti-67ec | prune 0.5 of 20261130-093157-pc-5070ti-113e |
| +0.0064 | 0.0005 | 3 | +0.0058 | +0.0067 | +0.0026 | +0.0101 | 20261202-143736-pc-5070ti-20c0 | prune 0.7 of 20261130-093157-pc-5070ti-113e |
| +0.0062 | 0.0004 | 2 | +0.0059 | +0.0065 | +0.0013 | +0.0111 | 20261130-144444-pc-5070ti-4a56 | prune 0.3 of 20261129-220744-pc-5070ti-1180 |
| +0.0061 | 0.0010 | 3 | +0.0050 | +0.0069 | +0.0014 | +0.0108 | 20261202-100152-pc-5070ti-29a1 | prune 0.3 of 20261130-093157-pc-5070ti-113e |
| +0.0055 | 0.0005 | 5 | +0.0050 | +0.0062 | +0.0020 | +0.0091 | 20261201-y2-v3-large-distil-d256-s16 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0054 | 0.0003 | 2 | +0.0052 | +0.0056 | +0.0004 | +0.0104 | 20261201-074839-pc-5070ti-4314 | prune 0.5 of 20261129-220744-pc-5070ti-1180 |
| +0.0050 | 0.0004 | 3 | +0.0047 | +0.0054 | -0.0001 | +0.0100 | 20261202-j2-v3-large-ffn1-s12 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |
| +0.0049 | 0.0000 | 2 | +0.0048 | +0.0049 | +0.0015 | +0.0082 | 20261203-l4-v3-large-d256-ffn1-s12 | distilled from 20261129-n3-v3-mid-born-again-k15-s11 |

## Second round by parent

The prune round (prune + finetune of a finished run, with its teacher) where it was run on two
or more seeds of one recipe, and its control (the finetune without pruning) likewise. Gain =
the mean of the runs started from a parent ('Mean after') minus that parent run's own
score. The round 'helps' a recipe only if the mean gain over its parents is above 2
standard errors of those gains (fixed 2026-12-01, before the runs made for it). Parents were
not chosen at random: the best seed is pruned first, and a lucky parent has less to gain.
Where a recipe has a prune round and its control on two or more common parents, a row 'minus
finetune only' follows: the mean over those parents of prune mean minus control mean, and
'the pruning adds something' only above 2 standard errors of it (rule written into the
control jobs on 2026-12-02 before they ran).
A measurement of the round; nothing is ranked or promoted from it.

| Tier | Recipe (parents) | Round | Parent run | Parent score | Seeds | Mean after | Gain |
|---|---|---|---|---|---|---|---|
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 20261201-a7-v3-nano-distil-n2-s13 | +0.0054 | 3 | +0.0072 | +0.0018 |
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 20261201-z8-v3-nano-distil-n2-s12 | +0.0050 | 1 | +0.0056 | +0.0006 |
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 20261201-b5-v3-nano-distil-n2-s16 | +0.0048 | 1 | +0.0050 | +0.0002 |
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 20261201-b4-v3-nano-distil-n2-s15 | +0.0038 | 1 | +0.0025 | -0.0013 |
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 20261201-a8-v3-nano-distil-n2-s14 | +0.0036 | 1 | +0.0050 | +0.0014 |
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | **all 5 parents** | | | | **+0.0005** (se 0.0005; helps: no) |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-n5-v3-nano-distil-n1-s11 | +0.0056 | 3 | +0.0073 | +0.0016 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261130-q1-v3-nano-holder-s12 | +0.0050 | 1 | +0.0046 | -0.0004 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-225048-pc-5070ti-cc88 | +0.0029 | 1 | +0.0047 | +0.0018 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-220333-pc-5070ti-72f0 | +0.0016 | 1 | +0.0032 | +0.0016 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | **all 4 parents** | | | | **+0.0012** (se 0.0005; helps: yes) |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 minus finetune only | **2 common parents** | | | | **+0.0000** (se 0.0005; the pruning adds something: no) |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261130-q1-v3-nano-holder-s12 | +0.0050 | 1 | +0.0041 | -0.0009 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261129-225048-pc-5070ti-cc88 | +0.0029 | 1 | +0.0051 | +0.0022 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | **all 2 parents** | | | | **+0.0007** (se 0.0015; helps: no) |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | 3 | +0.0049 | +0.0000 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261130-r6-v3-mid-holder-s14 | +0.0040 | 1 | +0.0043 | +0.0004 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-233641-pc-5070ti-d60d | +0.0016 | 1 | +0.0036 | +0.0019 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261130-q2-v3-mid-holder-s12 | +0.0009 | 1 | +0.0041 | +0.0032 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261130-q3-v3-mid-holder-s13 | +0.0008 | 1 | +0.0016 | +0.0008 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 20261129-215114-pc-5070ti-e5ee | +0.0000 | 1 | +0.0021 | +0.0021 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | **all 6 parents** | | | | **+0.0014** (se 0.0005; helps: yes) |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 minus finetune only | **6 common parents** | | | | **+0.0012** (se 0.0004; the pruning adds something: yes) |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261129-n2-v3-mid-born-again-k25-s11 | +0.0049 | 1 | +0.0037 | -0.0013 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261130-r6-v3-mid-holder-s14 | +0.0040 | 1 | +0.0028 | -0.0012 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261129-233641-pc-5070ti-d60d | +0.0016 | 1 | +0.0011 | -0.0005 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261130-q2-v3-mid-holder-s12 | +0.0009 | 1 | +0.0027 | +0.0017 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261130-q3-v3-mid-holder-s13 | +0.0008 | 1 | +0.0004 | -0.0004 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 20261129-215114-pc-5070ti-e5ee | +0.0000 | 1 | +0.0027 | +0.0027 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | **all 6 parents** | | | | **+0.0002** (se 0.0007; helps: no) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 20261201-y2-v3-large-distil-d256-s16 | +0.0062 | 3 | +0.0072 | +0.0009 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 20261130-x8-v3-large-distil-d256-s14 | +0.0057 | 1 | +0.0072 | +0.0015 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 20261130-w8-v3-large-distil-d256-s12 | +0.0056 | 1 | +0.0066 | +0.0010 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 20261130-x7-v3-large-distil-d256-s13 | +0.0051 | 1 | +0.0056 | +0.0005 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 20261201-y1-v3-large-distil-d256-s15 | +0.0050 | 1 | +0.0068 | +0.0018 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | **all 5 parents** | | | | **+0.0011** (se 0.0002; helps: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 minus finetune only | **3 common parents** | | | | **+0.0015** (se 0.0002; the pruning adds something: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | 20261129-220744-pc-5070ti-1180 | +0.0053 | 3 | +0.0069 | +0.0015 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | 20261129-n4-v3-large-distil-n3-s11 | +0.0046 | 1 | +0.0057 | +0.0011 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | 20261130-q4-v3-large-holder-s12 | +0.0042 | 1 | +0.0065 | +0.0024 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | 20261129-225506-pc-5070ti-fc25 | +0.0035 | 1 | +0.0047 | +0.0012 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | **all 4 parents** | | | | **+0.0015** (se 0.0003; helps: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 minus finetune only | **3 common parents** | | | | **+0.0021** (se 0.0004; the pruning adds something: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | finetune only | 20261129-220744-pc-5070ti-1180 | +0.0053 | 1 | +0.0051 | -0.0002 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | finetune only | 20261129-n4-v3-large-distil-n3-s11 | +0.0046 | 1 | +0.0042 | -0.0005 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | finetune only | 20261130-q4-v3-large-holder-s12 | +0.0042 | 1 | +0.0036 | -0.0005 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | finetune only | **all 3 parents** | | | | **-0.0004** (se 0.0001; helps: no) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | finetune only | 20261130-x8-v3-large-distil-d256-s14 | +0.0057 | 1 | +0.0057 | -0.0000 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | finetune only | 20261130-w8-v3-large-distil-d256-s12 | +0.0056 | 1 | +0.0056 | -0.0000 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | finetune only | 20261201-y1-v3-large-distil-d256-s15 | +0.0050 | 1 | +0.0050 | -0.0000 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | finetune only | **all 3 parents** | | | | **-0.0000** (se 0.0000; helps: no) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 | 20261202-j2-v3-large-ffn1-s12 | +0.0054 | 1 | +0.0071 | +0.0017 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 | 20261202-231840-pc-5070ti-5206 | +0.0048 | 1 | +0.0063 | +0.0015 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 | 20261202-j1-v3-large-ffn1-s11 | +0.0047 | 1 | +0.0057 | +0.0010 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 | **all 3 parents** | | | | **+0.0014** (se 0.0002; helps: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 minus finetune only | **3 common parents** | | | | **+0.0012** (se 0.0002; the pruning adds something: yes) |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | finetune only | 20261202-j2-v3-large-ffn1-s12 | +0.0054 | 1 | +0.0059 | +0.0005 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | finetune only | 20261202-231840-pc-5070ti-5206 | +0.0048 | 1 | +0.0047 | -0.0000 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | finetune only | 20261202-j1-v3-large-ffn1-s11 | +0.0047 | 1 | +0.0050 | +0.0003 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | finetune only | **all 3 parents** | | | | **+0.0002** (se 0.0001; helps: no) |

## Recipes after the second round

The same rounds, one row each: the recipe after the round over its parents (a parent's
runs are averaged first and count as one draw; sd is between parents) next to the recipe
as trained, over all its seeds. Where fewer parents than seeds were pruned they are a
chosen subset (the best seed first): compare 'Mean after' with 'Those parents before'
for the round alone, with 'Recipe as trained' only when every seed was pruned. Nothing
is ranked or promoted from this table, and no holder is decided on it.

| Tier | Recipe | Round | Parents | Mean after | sd | Those parents before | Recipe as trained | sd | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| nano | distilled from 20261129-n2-v3-mid-born-again-k25-s11 | prune 0.3 | 5 | +0.0051 | 0.0017 | +0.0045 | +0.0046 | 0.0007 | 6 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 4 | +0.0049 | 0.0017 | +0.0038 | +0.0037 | 0.0017 | 7 |
| nano | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 2 | +0.0046 | 0.0007 | +0.0039 | +0.0037 | 0.0017 | 7 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | prune 0.3 | 6 | +0.0035 | 0.0013 | +0.0021 | +0.0023 | 0.0017 | 8 |
| mid | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | finetune only | 6 | +0.0022 | 0.0012 | +0.0021 | +0.0023 | 0.0017 | 8 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | prune 0.3 | 5 | +0.0067 | 0.0006 | +0.0055 | +0.0055 | 0.0005 | 5 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | prune 0.3 | 4 | +0.0060 | 0.0010 | +0.0044 | +0.0042 | 0.0008 | 5 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 2 | finetune only | 3 | +0.0043 | 0.0007 | +0.0047 | +0.0042 | 0.0008 | 5 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 256, ffn 2 | finetune only | 3 | +0.0054 | 0.0004 | +0.0055 | +0.0055 | 0.0005 | 5 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | prune 0.3 | 3 | +0.0064 | 0.0007 | +0.0050 | +0.0050 | 0.0004 | 3 |
| large | distilled from 20261129-n3-v3-mid-born-again-k15-s11; d_model 384, ffn 1 | finetune only | 3 | +0.0052 | 0.0006 | +0.0050 | +0.0050 | 0.0004 | 3 |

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
| nano | +0.0037 | +0.0037 | 0.0017 | 7 | 7 | 20261129-n5-v3-nano-distil-n1-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0016 | 0.0017 | 20261130-000127-pc-5070ti-bd2c (+0.0053; mean +0.0073 over 3), 20261201-a7-v3-nano-distil-n2-s13 (+0.0046 over 6), 20261201-b6-v3-nano-prune30-a7-s12 (+0.0064; mean +0.0072 over 3), 20261201-060053-pc-5070ti-d3b2 (+0.0042; mean +0.0062 over 3) |
| mid | +0.0023 | +0.0023 | 0.0017 | 8 | 8 | 20261129-n2-v3-mid-born-again-k25-s11 | distilled from 20261129-n1-v3-mid-k9-batch2048-lr0003-s12 | 0.0015 | 0.0015 | 20261130-r1-v3-mid-prune30-n2-s12 (+0.0023; mean +0.0049 over 3), 20261201-y6-v3-mid-distil-d48-s15 (+0.0028 over 5), 20261202-213744-pc-5070ti-9dc0 (+0.0035 over 5), 20261203-185552-pc-5070ti-e0e2 (+0.0031 over 3), 20261202-182435-pc-5070ti-69a1 (+0.0024 over 3), 20261203-211647-pc-5070ti-66ed (+0.0027 over 3), 20261205-102217-pc-5070ti-a880 (+0.0027 over 3), 20261203-183607-pc-5070ti-d428 (+0.0024 over 3), 20261213-184636-pc-5070ti-d642 (+0.0035 over 3) |
| large | +0.0057 | +0.0069 | 0.0008 | 3 | 1 | 20261130-093157-pc-5070ti-113e | prune 0.3 of 20261129-220744-pc-5070ti-1180 | 0.0005 | 0.0014 | 20261201-a5-v3-large-prune30-y2-s13 (+0.0065; mean +0.0072 over 3) |
