# Leaderboard

Evaluation version 2: 329 finished runs. All versions: 2129 runs recorded, 1065 failed, 735 finished under other versions (not comparable, not shown).
Skill = 1 - model pinball / best-baseline pinball on purged walk-forward validation folds.
Positive means better than the baseline. The final holdout is not used here.
Every run in this table was selected on the same validation folds, so the best score is
biased upward by the number of runs tried; only the final holdout settles it.

## Champions

| Tier | Run | Score | Return skill | Vol skill | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| nano | 20261127-160602-pc-5070ti-5167 | +0.0480 | +0.0193 | +0.0767 | 0.000 | 19,454 | 92 | 0.158 | 0.651 |
| mid | 20261129-020503-pc-5070ti-682e | +0.0479 | +0.0191 | +0.0766 | 0.000 | 63,454 | 264 | 0.264 | 1.269 |
| large | 20261127-230440-pc-5070ti-c6bc | +0.0486 | +0.0192 | +0.0780 | 0.000 | 2,450,718 | 9593 | 1.708 | 6.339 |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| nano | 20261127-160602-pc-5070ti-5167 | +0.0480 | +0.0193 | +0.0767 | 0.000 | 19,454 | 92 | 0.158 | 0.651 |
| nano | 20261127-d3-distil-b1-nano-batch2048-s11 | +0.0479 | +0.0189 | +0.0770 | 0.000 | 19,454 | 92 | 0.159 | 0.725 |
| nano | 20261127-c1-distil-b1-nano-s11 | +0.0478 | +0.0197 | +0.0760 | 0.000 | 19,454 | 92 | 0.142 | 0.653 |
| nano | 20261127-h8-nano-distil-b1-alpha025-s11 | +0.0478 | +0.0202 | +0.0753 | 0.000 | 19,454 | 92 | 0.156 | 0.651 |
| nano | 20261128-i3-nano-distil-b1-drop03-s11 | +0.0475 | +0.0188 | +0.0762 | 0.000 | 19,454 | 92 | 0.166 | 0.652 |
| nano | 20261127-f6-prune50-c1-nano-teacher-b1 | +0.0474 | +0.0194 | +0.0754 | 0.000 | 19,454 | 92 | 0.148 | 0.652 |
| nano | 20261129-020019-pc-5070ti-d4b2 | +0.0474 | +0.0190 | +0.0757 | 0.000 | 19,454 | 92 | 0.158 | 0.651 |
| nano | 20261127-c2-distil-b1-nano-s12 | +0.0472 | +0.0183 | +0.0760 | 0.000 | 19,454 | 92 | 0.122 | 0.652 |
| nano | 20261128-130336-pc-5070ti-961e | +0.0470 | +0.0195 | +0.0745 | 0.000 | 13,214 | 68 | 0.135 | 0.528 |
| nano | 20261128-192829-pc-5070ti-e68f | +0.0468 | +0.0184 | +0.0752 | 0.000 | 19,454 | 92 | 0.116 | 0.651 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-020503-pc-5070ti-682e | +0.0479 | +0.0191 | +0.0766 | 0.000 | 63,454 | 264 | 0.264 | 1.269 |
| mid | 20261128-002357-pc-5070ti-aab0 | +0.0456 | +0.0163 | +0.0750 | 0.000 | 61,534 | 256 | 0.231 | 1.269 |
| mid | 20261127-f5-prune50-e1-mid-teacher-b1 | +0.0454 | +0.0159 | +0.0749 | 0.000 | 61,534 | 256 | 0.244 | 1.269 |
| mid | 20261127-225445-pc-5070ti-77af | +0.0453 | +0.0159 | +0.0746 | 0.000 | 61,534 | 256 | 0.245 | 1.269 |
| mid | 20261127-e1-mid-born-again-k15-s11 | +0.0452 | +0.0148 | +0.0756 | 0.000 | 61,534 | 256 | 0.246 | 1.269 |
| mid | 20261129-022431-pc-5070ti-79a7 | +0.0451 | +0.0171 | +0.0731 | 0.000 | 63,454 | 264 | 0.205 | 1.269 |
| mid | 20261128-223156-pc-5070ti-1f9e | +0.0447 | +0.0154 | +0.0741 | 0.000 | 61,534 | 256 | 0.244 | 1.087 |
| mid | 20261128-165046-pc-5070ti-f478 | +0.0447 | +0.0149 | +0.0745 | 0.000 | 63,454 | 264 | 0.278 | 1.087 |
| mid | 20261129-021358-pc-5070ti-c331 | +0.0447 | +0.0142 | +0.0751 | 0.000 | 63,454 | 264 | 0.282 | 1.269 |
| mid | 20261128-060146-pc-5070ti-3fa6 | +0.0444 | +0.0129 | +0.0759 | 0.000 | 61,534 | 256 | 0.245 | 1.087 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| large | 20261127-230440-pc-5070ti-c6bc | +0.0486 | +0.0192 | +0.0780 | 0.000 | 2,450,718 | 9593 | 1.708 | 6.339 |
| large | 20261128-203257-pc-5070ti-c3ec | +0.0477 | +0.0161 | +0.0793 | 0.000 | 4,389,918 | 17168 | 3.951 | 9.377 |
| large | 20261127-f3-large-distil-e1-s11 | +0.0468 | +0.0160 | +0.0776 | 0.000 | 2,450,718 | 9593 | 1.718 | 6.339 |
| large | 20261128-135902-pc-5070ti-7e8e | +0.0465 | +0.0158 | +0.0772 | 0.000 | 2,469,150 | 9665 | 1.063 | 4.389 |
| large | 20261128-220001-pc-5070ti-6ed1 | +0.0465 | +0.0175 | +0.0756 | 0.000 | 2,450,718 | 9593 | 1.719 | 2.001 |
| large | 20261128-032807-pc-5070ti-4cf6 | +0.0464 | +0.0166 | +0.0761 | 0.000 | 2,450,718 | 9593 | 1.663 | 2.0 |
| large | 20261128-042054-pc-5070ti-f321 | +0.0463 | +0.0155 | +0.0771 | 0.000 | 2,450,718 | 9593 | 1.753 | 6.339 |
| large | 20261128-i8-prune70-c6bc-large-teacher-e1 | +0.0461 | +0.0190 | +0.0733 | 0.000 | 2,450,718 | 9593 | 1.761 | 6.349 |
| large | 20261128-122001-pc-5070ti-2527 | +0.0461 | +0.0147 | +0.0774 | 0.000 | 2,469,150 | 9665 | 1.075 | 1.528 |
| large | 20261128-143520-pc-5070ti-b863 | +0.0460 | +0.0158 | +0.0762 | 0.000 | 4,813,086 | 18821 | 2.837 | 10.641 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0468 | 0.0010 | 3 | +0.0461 | +0.0480 | +0.0183 | +0.0754 | 20261127-160602-pc-5070ti-5167 | distilled from 20261127-155512-pc-5070ti-c1f5 |
| +0.0467 | 0.0014 | 3 | +0.0451 | +0.0478 | +0.0176 | +0.0758 | 20261127-c1-distil-b1-nano-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0466 | 0.0004 | 3 | +0.0463 | +0.0470 | +0.0185 | +0.0746 | 20261128-130336-pc-5070ti-961e | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0466 | 0.0018 | 2 | +0.0453 | +0.0478 | +0.0198 | +0.0734 | 20261127-h8-nano-distil-b1-alpha025-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0454 | 0.0028 | 2 | +0.0434 | +0.0474 | +0.0183 | +0.0725 | 20261129-020019-pc-5070ti-d4b2 | distilled from 20261127-230440-pc-5070ti-c6bc |
| +0.0443 | 0.0014 | 3 | +0.0427 | +0.0455 | +0.0137 | +0.0748 | 20261127-c3-distil-b1-nano-lr0003-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0431 | 0.0038 | 3 | +0.0391 | +0.0466 | +0.0164 | +0.0697 | 20261126-z6-nano-lr0003-s13 | trained directly |
| +0.0425 | 0.0002 | 2 | +0.0424 | +0.0426 | +0.0127 | +0.0723 | 20261128-192030-pc-5070ti-7174 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0420 | 0.0016 | 2 | +0.0409 | +0.0432 | +0.0131 | +0.0709 | 20261128-090019-pc-5070ti-22fa | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0405 | 0.0015 | 2 | +0.0395 | +0.0416 | +0.0118 | +0.0692 | 20261128-105247-pc-5070ti-1e9c | prune 0.5 of 20261127-c1-distil-b1-nano-s11 |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0459 | 0.0017 | 3 | +0.0447 | +0.0479 | +0.0168 | +0.0749 | 20261129-020503-pc-5070ti-682e | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0454 | 0.0002 | 3 | +0.0453 | +0.0456 | +0.0160 | +0.0748 | 20261128-002357-pc-5070ti-aab0 | prune 0.5 of 20261127-e1-mid-born-again-k15-s11 |
| +0.0437 | 0.0019 | 3 | +0.0416 | +0.0452 | +0.0141 | +0.0733 | 20261127-e1-mid-born-again-k15-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0432 | 0.0008 | 3 | +0.0423 | +0.0440 | +0.0145 | +0.0719 | 20261128-153348-pc-5070ti-89c2 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0430 | 0.0009 | 2 | +0.0424 | +0.0436 | +0.0130 | +0.0729 | 20261128-003347-pc-5070ti-5697 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0427 | 0.0000 | 2 | +0.0427 | +0.0427 | +0.0129 | +0.0725 | 20261128-105546-pc-5070ti-37aa | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0423 | 0.0000 | 2 | +0.0423 | +0.0423 | +0.0125 | +0.0721 | 20261128-142333-pc-5070ti-60be | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0405 | 0.0007 | 2 | +0.0400 | +0.0410 | +0.0116 | +0.0695 | 20261127-e3-mid-born-again-b1-s12 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0375 | 0.0017 | 3 | +0.0356 | +0.0387 | +0.0094 | +0.0656 | 20261127-b1-mid-k9-batch2048-lr0003-s12 | trained directly |
| +0.0365 | 0.0046 | 2 | +0.0332 | +0.0397 | +0.0070 | +0.0659 | 20261127-g2-mid-b1-evals4-s11 | trained directly |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0470 | 0.0015 | 3 | +0.0457 | +0.0486 | +0.0170 | +0.0771 | 20261127-230440-pc-5070ti-c6bc | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0456 | 0.0006 | 2 | +0.0452 | +0.0460 | +0.0155 | +0.0757 | 20261128-143520-pc-5070ti-b863 | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0440 | 0.0010 | 3 | +0.0433 | +0.0451 | +0.0143 | +0.0738 | 20261127-f1-large-distil-b1-s13 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0394 | 0.0013 | 2 | +0.0385 | +0.0403 | +0.0094 | +0.0695 | 20261129-012858-pc-5070ti-8ce9 | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0200 | 0.0035 | 4 | +0.0169 | +0.0243 | -0.0165 | +0.0564 | 20261127-c6-large-01c4-batch2048-lr0003-s11 | trained directly |
| +0.0158 | 0.0011 | 2 | +0.0150 | +0.0166 | -0.0011 | +0.0327 | 20261126-233941-pc-5070ti-ed9e | prune 0.85 of 20261126-193730-pc-5070ti-a13a |
| +0.0137 | 0.0025 | 2 | +0.0120 | +0.0154 | -0.0242 | +0.0516 | 20261126-193730-pc-5070ti-a13a | trained directly |
| +0.0132 | 0.0014 | 3 | +0.0117 | +0.0144 | -0.0252 | +0.0516 | 20261126-190159-pc-5070ti-01c4 | trained directly |
| +0.0102 | 0.0019 | 3 | +0.0080 | +0.0117 | -0.0102 | +0.0305 | 20261127-105639-pc-5070ti-8264 | prune 0.85 of 20261127-c6-large-01c4-batch2048-lr0003-s11 |
| +0.0083 | 0.0017 | 2 | +0.0070 | +0.0095 | -0.0340 | +0.0506 | 20261126-151135-pc-5070ti-725a | trained directly |

## Tier holders after seed noise

The configuration that holds each tier when a newcomer needs 3 seeds and a seed mean
above the holder's by more than 2 standard errors of the difference (noise = median seed
sd of the tier's confirmed configurations). Workers mutate, distil and prune from these, not
from the luckiest single run. 'Inside the margin' lists confirmed configurations with a higher
mean that did not clear it: not shown to be better, not shown to be worse.

| Tier | Mean score | sd | Seeds | Best run | How it was made | Noise | Margin | Inside the margin |
|---|---|---|---|---|---|---|---|---|
| nano | +0.0467 | 0.0014 | 3 | 20261127-c1-distil-b1-nano-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 | 0.0014 | 0.0023 | 20261127-160602-pc-5070ti-5167 (+0.0468 over 3) |
| mid | +0.0437 | 0.0019 | 3 | 20261127-e1-mid-born-again-k15-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 | 0.0018 | 0.0029 | 20261128-002357-pc-5070ti-aab0 (+0.0454 over 3), 20261129-020503-pc-5070ti-682e (+0.0459 over 3) |
| large | +0.0470 | 0.0015 | 3 | 20261127-230440-pc-5070ti-c6bc | distilled from 20261127-e1-mid-born-again-k15-s11 | 0.0017 | 0.0028 | - |
