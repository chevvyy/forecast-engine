# Leaderboard

> Board of evaluation version 2, which is closed: the current version of this track is
> 4. Scores of different versions are measured against different baselines, bars or folds
> (loop/PLANNER.md, 'Data pin and evaluation versions') and are never compared with each other.

Evaluation version 2: 401 finished runs. All versions: 2256 runs recorded, 1065 failed, 790 finished under other versions (not comparable, not shown).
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
| nano | 20261129-155132-pc-5070ti-9627 | +0.0500 | +0.0216 | +0.0784 | unconditional / har | 0.000 | 19,454 | 92 | 0.157 | 0.651 |
| mid | 20261129-020503-pc-5070ti-682e | +0.0479 | +0.0191 | +0.0766 | unconditional / har | 0.000 | 63,454 | 264 | 0.264 | 1.269 |
| large | 20261127-230440-pc-5070ti-c6bc | +0.0486 | +0.0192 | +0.0780 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.708 | 6.339 |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261129-155132-pc-5070ti-9627 | +0.0500 | +0.0216 | +0.0784 | unconditional / har | 0.000 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261129-155554-pc-5070ti-8c3c | +0.0500 | +0.0218 | +0.0782 | unconditional / har | 0.000 | 19,454 | 92 | 0.159 | 0.651 |
| nano | 20261129-141942-pc-5070ti-eb17 | +0.0498 | +0.0214 | +0.0782 | unconditional / har | 0.000 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261129-160010-pc-5070ti-964f | +0.0494 | +0.0214 | +0.0775 | unconditional / har | 0.000 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261129-141425-pc-5070ti-a03e | +0.0493 | +0.0206 | +0.0780 | unconditional / har | 0.000 | 19,454 | 92 | 0.16 | 0.651 |
| nano | 20261129-141144-pc-5070ti-e0bc | +0.0491 | +0.0211 | +0.0771 | unconditional / har | 0.000 | 19,454 | 92 | 0.157 | 0.651 |
| nano | 20261127-160602-pc-5070ti-5167 | +0.0480 | +0.0193 | +0.0767 | unconditional / har | 0.000 | 19,454 | 92 | 0.158 | 0.651 |
| nano | 20261127-d3-distil-b1-nano-batch2048-s11 | +0.0479 | +0.0189 | +0.0770 | unconditional / har | 0.000 | 19,454 | 92 | 0.159 | 0.725 |
| nano | 20261129-100439-pc-5070ti-7950 | +0.0479 | +0.0218 | +0.0739 | unconditional / har | 0.000 | 19,454 | 92 | 0.151 | 0.652 |
| nano | 20261127-c1-distil-b1-nano-s11 | +0.0478 | +0.0197 | +0.0760 | unconditional / har | 0.000 | 19,454 | 92 | 0.142 | 0.653 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-020503-pc-5070ti-682e | +0.0479 | +0.0191 | +0.0766 | unconditional / har | 0.000 | 63,454 | 264 | 0.264 | 1.269 |
| mid | 20261129-060559-pc-5070ti-5c6a | +0.0473 | +0.0193 | +0.0752 | unconditional / har | 0.000 | 63,454 | 264 | 0.281 | 1.087 |
| mid | 20261128-j1-mid-born-again-k25-s11 | +0.0471 | +0.0170 | +0.0772 | unconditional / har | 0.000 | 63,454 | 264 | 0.278 | 1.269 |
| mid | 20261129-193037-pc-5070ti-4f06 | +0.0465 | +0.0187 | +0.0742 | unconditional / har | 0.000 | 63,454 | 264 | 0.202 | 1.088 |
| mid | 20261129-l5-mid-finetune-k2-teacher-b1 | +0.0464 | +0.0166 | +0.0762 | unconditional / har | 0.000 | 63,454 | 264 | 0.251 | 1.087 |
| mid | 20261129-m2-mid-born-again-k25-s14 | +0.0462 | +0.0163 | +0.0761 | unconditional / har | 0.000 | 63,454 | 264 | 0.223 | 1.269 |
| mid | 20261129-l6-mid-finetune-j2-teacher-b1 | +0.0461 | +0.0155 | +0.0766 | unconditional / har | 0.000 | 63,454 | 264 | 0.28 | 1.087 |
| mid | 20261129-200115-pc-5070ti-da97 | +0.0459 | +0.0178 | +0.0739 | unconditional / har | 0.000 | 63,454 | 264 | 0.28 | 1.269 |
| mid | 20261128-002357-pc-5070ti-aab0 | +0.0456 | +0.0163 | +0.0750 | unconditional / har | 0.000 | 61,534 | 256 | 0.231 | 1.269 |
| mid | 20261127-f5-prune50-e1-mid-teacher-b1 | +0.0454 | +0.0159 | +0.0749 | unconditional / har | 0.000 | 61,534 | 256 | 0.244 | 1.269 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261127-230440-pc-5070ti-c6bc | +0.0486 | +0.0192 | +0.0780 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.708 | 6.339 |
| large | 20261128-203257-pc-5070ti-c3ec | +0.0477 | +0.0161 | +0.0793 | unconditional / har | 0.000 | 4,389,918 | 17168 | 3.951 | 9.377 |
| large | 20261129-041942-pc-5070ti-67c3 | +0.0477 | +0.0180 | +0.0773 | unconditional / har | 0.000 | 1,109,534 | 4354 | 0.914 | 3.779 |
| large | 20261129-065535-pc-5070ti-0651 | +0.0475 | +0.0172 | +0.0778 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.695 | 2.011 |
| large | 20261129-101500-pc-5070ti-43db | +0.0472 | +0.0165 | +0.0779 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.735 | 2.01 |
| large | 20261129-181843-pc-5070ti-7d8d | +0.0470 | +0.0182 | +0.0758 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.762 | 2.01 |
| large | 20261127-f3-large-distil-e1-s11 | +0.0468 | +0.0160 | +0.0776 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.718 | 6.339 |
| large | 20261128-135902-pc-5070ti-7e8e | +0.0465 | +0.0158 | +0.0772 | unconditional / har | 0.000 | 2,469,150 | 9665 | 1.063 | 4.389 |
| large | 20261128-220001-pc-5070ti-6ed1 | +0.0465 | +0.0175 | +0.0756 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.719 | 2.001 |
| large | 20261128-032807-pc-5070ti-4cf6 | +0.0464 | +0.0166 | +0.0761 | unconditional / har | 0.000 | 2,450,718 | 9593 | 1.663 | 2.0 |

## Configurations by seed mean

One row per configuration (same shape, training settings, teacher / parent) that ran with at
least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,
and the best single run is the luckiest seed. A score difference smaller than the sd column is
noise. Up to 10 per tier. Still selected on the validation folds, like everything here.

### nano

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0498 | 0.0003 | 3 | +0.0494 | +0.0500 | +0.0216 | +0.0780 | 20261129-155132-pc-5070ti-9627 | prune 0.5 of 20261129-141942-pc-5070ti-eb17 |
| +0.0494 | 0.0004 | 3 | +0.0491 | +0.0498 | +0.0210 | +0.0778 | 20261129-141942-pc-5070ti-eb17 | prune 0.3 of 20261127-c1-distil-b1-nano-s11 |
| +0.0469 | 0.0009 | 2 | +0.0462 | +0.0475 | +0.0180 | +0.0758 | 20261128-i3-nano-distil-b1-drop03-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0468 | 0.0010 | 3 | +0.0461 | +0.0480 | +0.0183 | +0.0754 | 20261127-160602-pc-5070ti-5167 | distilled from 20261127-155512-pc-5070ti-c1f5 |
| +0.0468 | 0.0010 | 5 | +0.0451 | +0.0478 | +0.0175 | +0.0760 | 20261127-c1-distil-b1-nano-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0466 | 0.0004 | 3 | +0.0463 | +0.0470 | +0.0185 | +0.0746 | 20261128-130336-pc-5070ti-961e | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0466 | 0.0018 | 2 | +0.0453 | +0.0478 | +0.0198 | +0.0734 | 20261127-h8-nano-distil-b1-alpha025-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0462 | 0.0024 | 3 | +0.0434 | +0.0479 | +0.0195 | +0.0730 | 20261129-100439-pc-5070ti-7950 | distilled from 20261127-230440-pc-5070ti-c6bc |
| +0.0459 | 0.0012 | 3 | +0.0448 | +0.0471 | +0.0163 | +0.0755 | 20261129-k8-nano-distil-b1-ffn1-d24-s12 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0446 | 0.0010 | 3 | +0.0437 | +0.0457 | +0.0170 | +0.0722 | 20261129-184801-pc-5070ti-9420 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |

### mid

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0469 | 0.0006 | 2 | +0.0465 | +0.0473 | +0.0190 | +0.0747 | 20261129-060559-pc-5070ti-5c6a | prune 0.5 of 20261129-020503-pc-5070ti-682e |
| +0.0454 | 0.0002 | 3 | +0.0453 | +0.0456 | +0.0160 | +0.0748 | 20261128-002357-pc-5070ti-aab0 | prune 0.5 of 20261127-e1-mid-born-again-k15-s11 |
| +0.0453 | 0.0018 | 7 | +0.0432 | +0.0479 | +0.0158 | +0.0749 | 20261129-020503-pc-5070ti-682e | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0438 | 0.0010 | 3 | +0.0429 | +0.0449 | +0.0149 | +0.0727 | 20261129-100839-pc-5070ti-5b06 | distilled from 20261127-230440-pc-5070ti-c6bc |
| +0.0432 | 0.0008 | 3 | +0.0423 | +0.0440 | +0.0145 | +0.0719 | 20261128-153348-pc-5070ti-89c2 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0431 | 0.0013 | 7 | +0.0416 | +0.0452 | +0.0135 | +0.0727 | 20261127-e1-mid-born-again-k15-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0430 | 0.0009 | 2 | +0.0424 | +0.0436 | +0.0130 | +0.0729 | 20261128-003347-pc-5070ti-5697 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0427 | 0.0000 | 2 | +0.0427 | +0.0427 | +0.0129 | +0.0725 | 20261128-105546-pc-5070ti-37aa | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0423 | 0.0000 | 2 | +0.0423 | +0.0423 | +0.0125 | +0.0721 | 20261128-142333-pc-5070ti-60be | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0405 | 0.0007 | 2 | +0.0400 | +0.0410 | +0.0116 | +0.0695 | 20261127-e3-mid-born-again-b1-s12 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |

### large

| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |
|---|---|---|---|---|---|---|---|---|
| +0.0466 | 0.0012 | 5 | +0.0456 | +0.0486 | +0.0161 | +0.0771 | 20261127-230440-pc-5070ti-c6bc | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0464 | 0.0005 | 3 | +0.0461 | +0.0470 | +0.0172 | +0.0756 | 20261129-181843-pc-5070ti-7d8d | prune 0.7 of 20261127-230440-pc-5070ti-c6bc |
| +0.0456 | 0.0006 | 2 | +0.0452 | +0.0460 | +0.0155 | +0.0757 | 20261128-143520-pc-5070ti-b863 | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0449 | 0.0024 | 2 | +0.0432 | +0.0465 | +0.0148 | +0.0749 | 20261128-135902-pc-5070ti-7e8e | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0440 | 0.0010 | 3 | +0.0433 | +0.0451 | +0.0143 | +0.0738 | 20261127-f1-large-distil-b1-s13 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 |
| +0.0394 | 0.0009 | 3 | +0.0385 | +0.0403 | +0.0092 | +0.0696 | 20261129-012858-pc-5070ti-8ce9 | distilled from 20261127-e1-mid-born-again-k15-s11 |
| +0.0368 | 0.0003 | 2 | +0.0366 | +0.0370 | +0.0164 | +0.0572 | 20261129-074244-pc-5070ti-5a52 | prune 0.85 of 20261127-230440-pc-5070ti-c6bc |
| +0.0200 | 0.0035 | 4 | +0.0169 | +0.0243 | -0.0165 | +0.0564 | 20261127-c6-large-01c4-batch2048-lr0003-s11 | trained directly |
| +0.0158 | 0.0011 | 2 | +0.0150 | +0.0166 | -0.0011 | +0.0327 | 20261126-233941-pc-5070ti-ed9e | prune 0.85 of 20261126-193730-pc-5070ti-a13a |
| +0.0137 | 0.0025 | 2 | +0.0120 | +0.0154 | -0.0242 | +0.0516 | 20261126-193730-pc-5070ti-a13a | trained directly |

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
| nano | +0.0468 | +0.0468 | 0.0010 | 5 | 5 | 20261127-c1-distil-b1-nano-s11 | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 | 0.0013 | 0.0016 | 20261127-160602-pc-5070ti-5167 (+0.0468 over 3), 20261129-141942-pc-5070ti-eb17 (+0.0483; mean +0.0494 over 3), 20261129-155132-pc-5070ti-9627 (+0.0483; mean +0.0498 over 3) |
| mid | +0.0453 | +0.0453 | 0.0018 | 7 | 7 | 20261129-020503-pc-5070ti-682e | distilled from 20261127-b1-mid-k9-batch2048-lr0003-s12 | 0.0017 | 0.0019 | - |
| large | +0.0466 | +0.0466 | 0.0012 | 5 | 5 | 20261127-230440-pc-5070ti-c6bc | distilled from 20261127-e1-mid-born-again-k15-s11 | 0.0012 | 0.0015 | - |
