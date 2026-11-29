# Leaderboard

> Board of evaluation version minute-2, which is closed: the current version of this track is
> minute-3. Scores of different versions are measured against different baselines, bars or folds
> (loop/PLANNER.md, 'Data pin and evaluation versions') and are never compared with each other.

Evaluation version minute-2: 125 finished runs. All versions: 2226 runs recorded, 1065 failed, 1036 finished under other versions (not comparable, not shown).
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
| nano | 20261128-032024-pc-5070ti-4c4b | +0.0373 | +0.0069 | +0.0677 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.063 | 0.097 |
| mid | 20261129-095945-pc-5070ti-f1b7 | +0.0369 | +0.0063 | +0.0675 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.11 | 0.124 |
| large | 20261127-160240-pc-5070ti-34b6 | +0.0244 | +0.0009 | +0.0480 | unconditional / har_tod | 0.002 | 2,156,072 | 8442 | 1.48 | 1.504 |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261128-032024-pc-5070ti-4c4b | +0.0373 | +0.0069 | +0.0677 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.063 | 0.097 |
| nano | 20261128-175743-pc-5070ti-f011 | +0.0368 | +0.0074 | +0.0662 | unconditional / har_tod | 0.000 | 10,792 | 55 | 0.06 | 0.098 |
| nano | 20261128-032340-pc-5070ti-40eb | +0.0358 | +0.0076 | +0.0640 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.062 | 0.097 |
| nano | 20261129-l4-minute2-nano-finetune-h1-teacher-a8 | +0.0354 | +0.0065 | +0.0642 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.062 | 0.098 |
| nano | 20261127-h4-minute2-nano-drop03-s11 | +0.0353 | +0.0064 | +0.0643 | unconditional / har_tod | 0.000 | 9,256 | 49 | 0.066 | 0.156 |
| nano | 20261127-h1-minute2-nano-patch16-drop03-s11 | +0.0346 | +0.0065 | +0.0626 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.064 | 0.098 |
| nano | 20261128-164237-pc-5070ti-312a | +0.0344 | +0.0039 | +0.0650 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.063 | 0.063 |
| nano | 20261128-095039-pc-5070ti-f800 | +0.0342 | +0.0031 | +0.0653 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.062 | 0.063 |
| nano | 20261127-h2-minute2-nano-patch16-drop03-s12 | +0.0342 | +0.0076 | +0.0607 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.063 | 0.098 |
| nano | 20261128-072603-pc-5070ti-e447 | +0.0339 | +0.0026 | +0.0651 | unconditional / har_tod | 0.000 | 10,984 | 56 | 0.062 | 0.063 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-095945-pc-5070ti-f1b7 | +0.0369 | +0.0063 | +0.0675 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.11 | 0.124 |
| mid | 20261129-062840-pc-5070ti-a8d7 | +0.0365 | +0.0061 | +0.0670 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.121 | 0.124 |
| mid | 20261129-062753-pc-5070ti-3ca6 | +0.0365 | +0.0063 | +0.0667 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.125 | 0.124 |
| mid | 20261129-061642-pc-5070ti-2ee6 | +0.0364 | +0.0056 | +0.0673 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.126 | 0.124 |
| mid | 20261129-061730-pc-5070ti-eb7a | +0.0362 | +0.0060 | +0.0665 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.123 | 0.124 |
| mid | 20261129-061153-pc-5070ti-f850 | +0.0358 | +0.0062 | +0.0655 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.129 | 0.124 |
| mid | 20261129-k7-minute2-mid-finetune-j6-teacher-a8 | +0.0358 | +0.0062 | +0.0655 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.124 | 0.123 |
| mid | 20261129-k6-minute2-mid-prune30-ff56-teacher-a8 | +0.0350 | +0.0061 | +0.0639 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.125 | 0.124 |
| mid | 20261128-j6-minute2-mid-patch16-k25-lb60-s12 | +0.0348 | +0.0049 | +0.0647 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.124 | 0.123 |
| mid | 20261129-132843-pc-5070ti-010b | +0.0347 | +0.0063 | +0.0632 | unconditional / har_tod | 0.000 | 70,120 | 290 | 0.09 | 0.124 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261127-160240-pc-5070ti-34b6 | +0.0244 | +0.0009 | +0.0480 | unconditional / har_tod | 0.002 | 2,156,072 | 8442 | 1.48 | 1.504 |
| large | 20261128-065047-pc-5070ti-9951 | +0.0223 | +0.0021 | +0.0424 | unconditional / har_tod | 0.001 | 2,156,072 | 8442 | 1.522 | 1.499 |
| large | 20261128-073117-pc-5070ti-ae63 | +0.0205 | -0.0061 | +0.0471 | unconditional / har_tod | 0.116 | 2,156,072 | 8442 | 1.225 | 1.507 |
| large | 20261129-111113-pc-5070ti-89db | +0.0201 | -0.0106 | +0.0508 | unconditional / har_tod | 0.540 | 2,156,072 | 8442 | 1.502 | 1.507 |
| large | 20261127-080923-pc-5070ti-2dea | +0.0197 | +0.0025 | +0.0370 | unconditional / har_tod | 0.011 | 2,156,072 | 8442 | 1.489 | 1.501 |
| large | 20261128-025803-pc-5070ti-d608 | +0.0171 | -0.0063 | +0.0404 | unconditional / har_tod | 0.228 | 2,153,000 | 8430 | 2.55 | 2.431 |
| large | 20261128-200919-pc-5070ti-cdae | +0.0169 | +0.0025 | +0.0313 | unconditional / har_tod | 0.004 | 2,156,072 | 8442 | 1.538 | 5.738 |
| large | 20261129-151110-pc-5070ti-908a | +0.0167 | -0.0189 | +0.0523 | unconditional / har_tod | 0.715 | 2,156,072 | 8442 | 1.493 | 1.507 |
| large | 20261128-090921-pc-5070ti-d12b | +0.0156 | -0.0015 | +0.0327 | unconditional / har_tod | 0.149 | 2,156,072 | 8442 | 1.474 | 1.499 |
| large | 20261128-095113-pc-5070ti-4214 | +0.0150 | -0.0053 | +0.0353 | unconditional / har_tod | 0.288 | 2,156,072 | 8442 | 1.396 | 1.499 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0344 | 0.0020 | 6 | +0.0313 | +0.0373 | +0.0073 | +0.0616 | 20261128-032024-pc-5070ti-4c4b | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0343 | 0.0002 | 2 | +0.0342 | +0.0344 | +0.0035 | +0.0651 | 20261128-164237-pc-5070ti-312a | prune 0.5 of 20261128-032024-pc-5070ti-4c4b |
| +0.0333 | 0.0017 | 3 | +0.0323 | +0.0353 | +0.0063 | +0.0603 | 20261127-h4-minute2-nano-drop03-s11 | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0307 | 0.0018 | 3 | +0.0293 | +0.0328 | +0.0065 | +0.0549 | 20261127-141843-pc-5070ti-b91f | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0298 | 0.0002 | 2 | +0.0297 | +0.0299 | +0.0074 | +0.0522 | 20261128-025347-pc-5070ti-27b5 | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0241 | 0.0027 | 4 | +0.0206 | +0.0266 | +0.0013 | +0.0468 | 20261127-a7-minute2-nano-s12 | trained directly |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0366 | 0.0002 | 3 | +0.0365 | +0.0369 | +0.0062 | +0.0671 | 20261129-095945-pc-5070ti-f1b7 | prune 0.5 of 20261129-061642-pc-5070ti-2ee6 |
| +0.0362 | 0.0003 | 3 | +0.0358 | +0.0364 | +0.0059 | +0.0665 | 20261129-061642-pc-5070ti-2ee6 | prune 0.3 of 20261128-j6-minute2-mid-patch16-k25-lb60-s12 |
| +0.0335 | 0.0012 | 4 | +0.0320 | +0.0348 | +0.0050 | +0.0621 | 20261128-j6-minute2-mid-patch16-k25-lb60-s12 | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0292 | 0.0025 | 5 | +0.0264 | +0.0318 | +0.0048 | +0.0536 | 20261128-014724-pc-5070ti-ffa9 | distilled from 20261127-a8-minute2-mid-s11 |
| +0.0281 | 0.0017 | 3 | +0.0261 | +0.0291 | -0.0003 | +0.0565 | 20261128-073435-pc-5070ti-40a3 | distilled from 20261127-160240-pc-5070ti-34b6 |
| +0.0259 | 0.0035 | 4 | +0.0218 | +0.0298 | +0.0030 | +0.0488 | 20261127-a8-minute2-mid-s11 | trained directly |
| +0.0209 | 0.0069 | 2 | +0.0161 | +0.0258 | +0.0035 | +0.0383 | 20261128-083938-pc-5070ti-5c9e | trained directly |
| +0.0189 | 0.0008 | 3 | +0.0181 | +0.0196 | -0.0007 | +0.0385 | 20261128-091238-pc-5070ti-b001 | prune 0.5 of 20261127-a8-minute2-mid-s11 |
| +0.0169 | 0.0029 | 2 | +0.0148 | +0.0189 | +0.0016 | +0.0321 | 20261127-060827-pc-5070ti-5f02 | prune 0.7 of 20261127-a8-minute2-mid-s11 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0191 | 0.0021 | 3 | +0.0167 | +0.0205 | -0.0119 | +0.0501 | 20261128-073117-pc-5070ti-ae63 | prune 0.5 of 20261127-160240-pc-5070ti-34b6 |
| +0.0149 | 0.0078 | 5 | +0.0044 | +0.0244 | -0.0036 | +0.0334 | 20261127-160240-pc-5070ti-34b6 | trained directly |
| +0.0048 | 0.0058 | 3 | +0.0001 | +0.0113 | -0.0164 | +0.0260 | 20261127-074648-pc-5070ti-b723 | trained directly |
| -0.0503 | 0.0147 | 2 | -0.0607 | -0.0399 | -0.0520 | -0.0486 | 20261127-202719-pc-5070ti-a08c | trained directly |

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
| nano | +0.0344 | +0.0344 | 0.0020 | 6 | 6 | 20261128-032024-pc-5070ti-4c4b | distilled from 20261127-a8-minute2-mid-s11 | 0.0019 | 0.0022 | - |
| mid | +0.0335 | +0.0335 | 0.0012 | 4 | 4 | 20261128-j6-minute2-mid-patch16-k25-lb60-s12 | distilled from 20261127-a8-minute2-mid-s11 | 0.0021 | 0.0030 | 20261129-061642-pc-5070ti-2ee6 (+0.0349; mean +0.0362 over 3), 20261129-095945-pc-5070ti-f1b7 (+0.0351; mean +0.0366 over 3) |
| large | +0.0149 | +0.0149 | 0.0078 | 5 | 5 | 20261127-160240-pc-5070ti-34b6 | trained directly | 0.0068 | 0.0086 | - |
