# Leaderboard

Evaluation version minute-3: 152 finished runs in 104 configurations. All versions: 2803 runs recorded, 1065 failed, 1570 finished under other versions (not comparable, not shown). 9 int8 measurements of finished runs (quantize jobs) are not runs and are not ranked. 7 ensemble measurements (ensemble jobs) are not runs and are not ranked. Since 2026-12-05T20:08+00:00: 9 finished, 0 measured, 0 failed (version minute-3).
Skill = 1 - model pinball / best-baseline pinball on purged walk-forward validation folds.
Positive means better than the baseline. The final holdout is not used here.
'Baselines' names the return / volatility baseline that had the lowest loss and that the run
is therefore scored against (candidates are fixed per evaluation version: see the note on
versions in loop/PLANNER.md).
Every run in this table was selected on the same validation folds, so the best score is
biased upward by the number of runs tried; only the final holdout settles it.

## Finished runs since 2026-12-05T20:08+00:00

By tier and by who wrote the job (the planner's queue or the worker's own proposals). 'Above the
holder' counts single runs above the value of the tier's holder ('Tier holders after seed noise'):
one run against a seed mean, so a run that is no better is above it about as often as not. A
description of the cycle: it ranks and promotes nothing.

| Tier | Origin | Runs | Mean score | Best score | Holder's value | Above the holder |
|---|---|---|---|---|---|---|
| nano | planner | 2 | +0.0030 | +0.0033 | +0.0035 | 0 |
| nano | worker | 1 | +0.0012 | +0.0012 | +0.0035 | 0 |
| mid | planner | 2 | +0.0020 | +0.0029 | +0.0025 | 1 |
| mid | worker | 2 | +0.0014 | +0.0028 | +0.0025 | 1 |
| large | worker | 2 | -0.0047 | -0.0045 | -0.0025 | 0 |

## Champions

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261202-g5-minute3-nano-finetune-c02c-s14 | +0.0063 | +0.0015 | +0.0111 | har_tod_scaled / gbdt | 0.092 | 10,984 | 56 | 0.045 | 0.098 |
| mid | 20261202-e3-minute3-mid-prune30-n7-s12 | +0.0056 | -0.0001 | +0.0112 | har_tod_scaled / gbdt | 0.274 | 70,120 | 290 | 0.088 | 0.124 |
| large | 20261203-000621-pc-5070ti-601a | -0.0009 | +0.0018 | -0.0036 | har_tod_scaled / gbdt | 0.846 | 2,217,512 | 8682 | 1.133 | 1.053 |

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
| nano | 20261201-a4-minute3-nano-ensemble-holder-3 | 3 | +0.0050 | +0.0012 | +0.0088 | +0.0039 | +0.0011 | -0.0005 | no | 32,952 | 0.173 | yes |
| mid | 20261201-b3-minute3-mid-ensemble-holder-3 | 3 | +0.0047 | -0.0007 | +0.0102 | +0.0028 | +0.0019 | +0.0004 | no | 210,360 | 0.341 | yes |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261202-g5-minute3-nano-finetune-c02c-s14 | +0.0063 | +0.0015 | +0.0111 | har_tod_scaled / gbdt | 0.092 | 10,984 | 56 | 0.045 | 0.098 |
| nano | 20261201-022148-pc-5070ti-704a | +0.0062 | +0.0019 | +0.0105 | har_tod_scaled / gbdt | 0.063 | 10,984 | 56 | 0.065 | 0.097 |
| nano | 20261202-102515-pc-5070ti-d685 | +0.0062 | +0.0010 | +0.0113 | har_tod_scaled / gbdt | 0.087 | 10,984 | 56 | 0.045 | 0.097 |
| nano | 20261201-072250-pc-5070ti-e270 | +0.0060 | +0.0020 | +0.0100 | har_tod_scaled / gbdt | 0.075 | 10,984 | 56 | 0.062 | 0.097 |
| nano | 20261202-f1-minute3-nano-finetune-c02c-s12 | +0.0058 | +0.0009 | +0.0108 | har_tod_scaled / gbdt | 0.134 | 10,984 | 56 | 0.046 | 0.098 |
| nano | 20261201-033731-pc-5070ti-539a | +0.0057 | +0.0017 | +0.0097 | har_tod_scaled / gbdt | 0.092 | 10,984 | 56 | 0.062 | 0.097 |
| nano | 20261201-230046-pc-5070ti-d4b0 | +0.0056 | +0.0007 | +0.0106 | har_tod_scaled / gbdt | 0.199 | 15,688 | 74 | 0.063 | 0.106 |
| nano | 20261202-g4-minute3-nano-finetune-c02c-s13 | +0.0056 | +0.0016 | +0.0096 | har_tod_scaled / gbdt | 0.121 | 10,984 | 56 | 0.065 | 0.098 |
| nano | 20261129-235948-pc-5070ti-c02c | +0.0055 | +0.0012 | +0.0099 | har_tod_scaled / gbdt | 0.116 | 10,984 | 56 | 0.062 | 0.097 |
| nano | 20261202-i4-minute3-nano-rerun-c02c-s191845 | +0.0055 | +0.0012 | +0.0099 | har_tod_scaled / gbdt | 0.116 | 10,984 | 56 | 0.057 | 0.098 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261202-e3-minute3-mid-prune30-n7-s12 | +0.0056 | -0.0001 | +0.0112 | har_tod_scaled / gbdt | 0.274 | 70,120 | 290 | 0.088 | 0.124 |
| mid | 20261202-f4-minute3-mid-finetune-70d1-s12 | +0.0055 | -0.0017 | +0.0126 | har_tod_scaled / gbdt | 0.471 | 70,120 | 290 | 0.091 | 0.124 |
| mid | 20261202-g7-minute3-mid-finetune-70d1-s14 | +0.0055 | -0.0012 | +0.0121 | har_tod_scaled / gbdt | 0.373 | 70,120 | 290 | 0.131 | 0.123 |
| mid | 20261202-102422-pc-5070ti-fe51 | +0.0054 | +0.0002 | +0.0105 | har_tod_scaled / gbdt | 0.287 | 70,120 | 290 | 0.089 | 0.124 |
| mid | 20261202-092954-pc-5070ti-f0cc | +0.0052 | -0.0003 | +0.0107 | har_tod_scaled / gbdt | 0.351 | 70,120 | 290 | 0.103 | 0.124 |
| mid | 20261202-f5-minute3-mid-finetune-n7-s12 | +0.0051 | -0.0005 | +0.0108 | har_tod_scaled / gbdt | 0.413 | 70,120 | 290 | 0.125 | 0.124 |
| mid | 20261201-182123-pc-5070ti-489a | +0.0051 | -0.0011 | +0.0113 | har_tod_scaled / gbdt | 0.420 | 70,120 | 290 | 0.093 | 0.124 |
| mid | 20261202-g6-minute3-mid-finetune-70d1-s13 | +0.0048 | -0.0017 | +0.0113 | har_tod_scaled / gbdt | 0.537 | 70,120 | 290 | 0.123 | 0.123 |
| mid | 20261201-150843-pc-5070ti-8c3a | +0.0048 | -0.0015 | +0.0111 | har_tod_scaled / gbdt | 0.552 | 70,120 | 290 | 0.127 | 0.123 |
| mid | 20261201-120358-pc-5070ti-7c34 | +0.0047 | -0.0015 | +0.0108 | har_tod_scaled / gbdt | 0.542 | 70,120 | 290 | 0.126 | 0.124 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261203-000621-pc-5070ti-601a | -0.0009 | +0.0018 | -0.0036 | har_tod_scaled / gbdt | 0.846 | 2,217,512 | 8682 | 1.133 | 1.053 |
| large | 20261205-105528-pc-5070ti-0735 | -0.0011 | +0.0007 | -0.0029 | har_tod_scaled / gbdt | 0.971 | 6,532,648 | 25564 | 2.264 | 2.696 |
| large | 20261203-m3-minute3-large-ffn1-s11 | -0.0012 | +0.0001 | -0.0025 | har_tod_scaled / gbdt | 0.869 | 641,576 | 2526 | 0.605 | 1.005 |
| large | 20261203-001934-pc-5070ti-a810 | -0.0018 | -0.0019 | -0.0016 | har_tod_scaled / gbdt | 0.529 | 2,217,512 | 8682 | 1.152 | 1.053 |
| large | 20261203-152815-pc-5070ti-7533 | -0.0022 | -0.0001 | -0.0044 | har_tod_scaled / gbdt | 0.710 | 1,166,888 | 4578 | 0.766 | 1.594 |
| large | 20261203-121653-pc-5070ti-c022 | -0.0023 | -0.0019 | -0.0026 | har_tod_scaled / gbdt | 0.545 | 2,217,512 | 8682 | 0.839 | 0.793 |
| large | 20261205-114328-pc-5070ti-ec6b | -0.0041 | -0.0016 | -0.0067 | har_tod_scaled / gbdt | 0.181 | 2,217,512 | 8682 | 0.721 | 0.511 |
| large | 20261205-212027-pc-5070ti-25b3 | -0.0045 | -0.0026 | -0.0065 | har_tod_scaled / gbdt | 0.186 | 2,217,512 | 8682 | 0.854 | 0.51 |
| large | 20261130-025549-pc-5070ti-3a81 | -0.0046 | -0.0026 | -0.0066 | har_tod_scaled / gbdt | 0.278 | 2,199,080 | 8610 | 2.428 | 1.523 |
| large | 20261205-234447-pc-5070ti-dd28 | -0.0049 | -0.0014 | -0.0083 | har_tod_scaled / gbdt | 0.281 | 2,196,008 | 8598 | 3.641 | 9.489 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0060 | 0.0003 | 3 | +0.0057 | +0.0062 | +0.0019 | +0.0101 | 20261201-022148-pc-5070ti-704a | prune 0.5 of 20261129-235948-pc-5070ti-c02c |
| +0.0059 | 0.0004 | 3 | +0.0056 | +0.0063 | +0.0013 | +0.0105 | 20261202-g5-minute3-nano-finetune-c02c-s14 | prune None of 20261129-235948-pc-5070ti-c02c |
| +0.0041 | 0.0006 | 3 | +0.0035 | +0.0047 | +0.0013 | +0.0068 | 20261202-h2-minute3-nano-epochs80-s191845 | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0040 | 0.0015 | 2 | +0.0029 | +0.0050 | +0.0012 | +0.0067 | 20261201-235202-pc-5070ti-a485 | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0037 | 0.0011 | 2 | +0.0030 | +0.0045 | -0.0010 | +0.0085 | 20261201-213518-pc-5070ti-2489 | distilled from 20261129-233116-pc-5070ti-70d1 |
| +0.0035 | 0.0013 | 5 | +0.0024 | +0.0055 | +0.0013 | +0.0058 | 20261129-235948-pc-5070ti-c02c | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0035 | 0.0015 | 2 | +0.0025 | +0.0045 | +0.0003 | +0.0066 | 20261201-233458-pc-5070ti-176d | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0029 | 0.0009 | 3 | +0.0019 | +0.0035 | -0.0011 | +0.0070 | 20261130-092608-pc-5070ti-4e57 | distilled from 20261130-025549-pc-5070ti-3a81 |
| -0.0080 | 0.0000 | 2 | -0.0080 | -0.0080 | +0.0020 | -0.0179 | 20261130-041011-pc-5070ti-47bc | prune 0.85 of 20261129-235948-pc-5070ti-c02c |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0054 | 0.0002 | 3 | +0.0052 | +0.0056 | -0.0000 | +0.0108 | 20261202-e3-minute3-mid-prune30-n7-s12 | prune 0.3 of 20261129-n7-minute3-mid-patch16-k25-lb60-s12 |
| +0.0052 | 0.0004 | 3 | +0.0048 | +0.0055 | -0.0015 | +0.0120 | 20261202-f4-minute3-mid-finetune-70d1-s12 | prune None of 20261129-233116-pc-5070ti-70d1 |
| +0.0048 | 0.0002 | 3 | +0.0047 | +0.0051 | -0.0014 | +0.0111 | 20261201-182123-pc-5070ti-489a | prune 0.3 of 20261129-233116-pc-5070ti-70d1 |
| +0.0031 | 0.0012 | 3 | +0.0017 | +0.0041 | -0.0010 | +0.0072 | 20261202-h4-minute3-mid-patience10-s12 | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0025 | 0.0019 | 5 | -0.0000 | +0.0044 | -0.0013 | +0.0063 | 20261129-233116-pc-5070ti-70d1 | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0015 | 0.0027 | 2 | -0.0004 | +0.0034 | -0.0003 | +0.0033 | 20261203-p2-minute3-mid-d128-s12 | distilled from 20261129-n6-minute3-mid-s11 |
| +0.0012 | 0.0011 | 2 | +0.0005 | +0.0020 | +0.0003 | +0.0022 | 20261203-p6-minute3-mid-d32-s12 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0008 | 0.0020 | 2 | -0.0022 | +0.0006 | -0.0007 | -0.0009 | 20261203-p8-minute3-mid-lb120-s12 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0017 | 0.0015 | 3 | -0.0028 | +0.0001 | -0.0011 | -0.0023 | 20261205-184705-pc-5070ti-25c8 | distilled from 20261129-n6-minute3-mid-s11 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| -0.0025 | 0.0022 | 3 | -0.0050 | -0.0009 | -0.0015 | -0.0036 | 20261203-000621-pc-5070ti-601a | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0041 | 0.0041 | 2 | -0.0070 | -0.0012 | -0.0014 | -0.0068 | 20261203-m3-minute3-large-ffn1-s11 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0053 | 0.0003 | 2 | -0.0055 | -0.0051 | -0.0042 | -0.0063 | 20261203-m2-minute3-large-ffn2-s12 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0066 | 0.0017 | 3 | -0.0079 | -0.0046 | -0.0020 | -0.0111 | 20261130-025549-pc-5070ti-3a81 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0081 | 0.0009 | 2 | -0.0088 | -0.0075 | -0.0007 | -0.0156 | 20261202-104337-pc-5070ti-c64e | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0101 | 0.0035 | 2 | -0.0127 | -0.0076 | -0.0071 | -0.0132 | 20261130-162555-pc-5070ti-d100 | prune 0.5 of 20261130-025549-pc-5070ti-3a81 |
| -0.0110 | 0.0018 | 2 | -0.0123 | -0.0098 | -0.0056 | -0.0164 | 20261202-180929-pc-5070ti-5412 | prune 0.7 of 20261130-025549-pc-5070ti-3a81 |
| -0.0140 | 0.0108 | 2 | -0.0217 | -0.0064 | -0.0024 | -0.0256 | 20261201-233639-pc-5070ti-3de4 | distilled from 20261129-n6-minute3-mid-s11 |
| -0.0282 | 0.0038 | 3 | -0.0324 | -0.0252 | -0.0150 | -0.0415 | 20261129-233237-pc-5070ti-ff33 | trained directly |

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
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 | 20261129-235948-pc-5070ti-c02c | +0.0055 | 3 | +0.0060 | +0.0004 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 | 20261129-n8-minute3-nano-patch16-drop03-s11 | +0.0037 | 1 | +0.0050 | +0.0013 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 | 20261130-000450-pc-5070ti-8e6b | +0.0024 | 1 | +0.0041 | +0.0018 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 | **all 3 parents** | | | | **+0.0012** (se 0.0004; helps: yes) |
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 minus finetune only | **3 common parents** | | | | **+0.0001** (se 0.0001; the pruning adds something: no) |
| nano | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261129-235948-pc-5070ti-c02c | +0.0055 | 3 | +0.0059 | +0.0004 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261129-n8-minute3-nano-patch16-drop03-s11 | +0.0037 | 1 | +0.0050 | +0.0013 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261130-000450-pc-5070ti-8e6b | +0.0024 | 1 | +0.0039 | +0.0016 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | finetune only | **all 3 parents** | | | | **+0.0011** (se 0.0004; helps: yes) |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 | 20261129-233116-pc-5070ti-70d1 | +0.0044 | 3 | +0.0048 | +0.0005 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 | 20261129-n7-minute3-mid-patch16-k25-lb60-s12 | +0.0041 | 3 | +0.0054 | +0.0013 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 | 20261129-232941-pc-5070ti-8e00 | -0.0000 | 1 | +0.0013 | +0.0014 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 | **all 3 parents** | | | | **+0.0010** (se 0.0003; helps: yes) |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 minus finetune only | **3 common parents** | | | | **+0.0002** (se 0.0003; the pruning adds something: no) |
| mid | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261129-233116-pc-5070ti-70d1 | +0.0044 | 3 | +0.0052 | +0.0009 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261129-n7-minute3-mid-patch16-k25-lb60-s12 | +0.0041 | 1 | +0.0051 | +0.0010 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 20261129-232941-pc-5070ti-8e00 | -0.0000 | 1 | +0.0006 | +0.0006 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | finetune only | **all 3 parents** | | | | **+0.0008** (se 0.0001; helps: yes) |

## Recipes after the second round

The same rounds, one row each: the recipe after the round over its parents (a parent's
runs are averaged first and count as one draw; sd is between parents) next to the recipe
as trained, over all its seeds. Where fewer parents than seeds were pruned they are a
chosen subset (the best seed first): compare 'Mean after' with 'Those parents before'
for the round alone, with 'Recipe as trained' only when every seed was pruned. Nothing
is ranked or promoted from this table, and no holder is decided on it.

| Tier | Recipe | Round | Parents | Mean after | sd | Those parents before | Recipe as trained | sd | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| nano | distilled from 20261129-n6-minute3-mid-s11 | prune 0.5 | 3 | +0.0051 | 0.0009 | +0.0039 | +0.0035 | 0.0013 | 5 |
| nano | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 3 | +0.0050 | 0.0010 | +0.0039 | +0.0035 | 0.0013 | 5 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | prune 0.3 | 3 | +0.0039 | 0.0022 | +0.0028 | +0.0025 | 0.0019 | 5 |
| mid | distilled from 20261129-n6-minute3-mid-s11 | finetune only | 3 | +0.0037 | 0.0027 | +0.0028 | +0.0025 | 0.0019 | 5 |

## Prune against its control, by parent

What the pruning adds to a second round beyond the extra training: on one parent run, the
seeds of a prune round next to the seeds of the same round without pruning (same training
settings and teacher). Difference = prune mean minus control mean; the prune 'adds
something' only if it is above 2 standard errors of that difference (rule written into
the control jobs on 2026-12-02 before they ran). Every run on a row starts from the same
weights: a row speaks for that parent run, not for its recipe. A measurement; nothing is
ranked or promoted from it.

| Tier | Parent run | Parent score | Round | Seeds | Prune mean | sd | Control seeds | Control mean | sd | Difference | se | Adds something |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261129-235948-pc-5070ti-c02c | +0.0055 | prune 0.5 | 3 | +0.0060 | 0.0003 | 3 | +0.0059 | 0.0004 | +0.0001 | 0.0003 | no |
| nano | 20261129-235948-pc-5070ti-c02c | +0.0055 | prune 0.85 | 2 | -0.0080 | 0.0000 | 3 | +0.0059 | 0.0004 | -0.0139 | 0.0002 | no |
| mid | 20261129-233116-pc-5070ti-70d1 | +0.0044 | prune 0.3 | 3 | +0.0048 | 0.0002 | 3 | +0.0052 | 0.0004 | -0.0004 | 0.0003 | no |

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
| nano | +0.0035 | +0.0035 | 0.0013 | 5 | 5 | 20261129-235948-pc-5070ti-c02c | distilled from 20261129-n6-minute3-mid-s11 | 0.0009 | 0.0011 | 20261201-022148-pc-5070ti-704a (+0.0040; mean +0.0060 over 3), 20261202-g5-minute3-nano-finetune-c02c-s14 (+0.0039; mean +0.0059 over 3), 20261202-h2-minute3-nano-epochs80-s191845 (+0.0041 over 3) |
| mid | +0.0025 | +0.0025 | 0.0019 | 5 | 5 | 20261129-233116-pc-5070ti-70d1 | distilled from 20261129-n6-minute3-mid-s11 | 0.0015 | 0.0019 | 20261201-182123-pc-5070ti-489a (+0.0029; mean +0.0048 over 3), 20261202-e3-minute3-mid-prune30-n7-s12 (+0.0038; mean +0.0054 over 3), 20261202-f4-minute3-mid-finetune-70d1-s12 (+0.0033; mean +0.0052 over 3), 20261202-h4-minute3-mid-patience10-s12 (+0.0031 over 3) |
| large | -0.0025 | -0.0025 | 0.0022 | 3 | 3 | 20261203-000621-pc-5070ti-601a | distilled from 20261129-n6-minute3-mid-s11 | 0.0022 | 0.0036 | - |
