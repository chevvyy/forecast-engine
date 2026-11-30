# Leaderboard

> Board of evaluation version 4, which is closed: the current version of this track is
> 3. Scores of different versions are measured against different baselines, bars or folds
> (loop/PLANNER.md, 'Data pin and evaluation versions') and are never compared with each other.

Evaluation version 4: 5 finished runs. All versions: 2260 runs recorded, 1065 failed, 1190 finished under other versions (not comparable, not shown).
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
| nano | 20261129-p5-v4-nano-distil-p1-s11 | +0.0025 | +0.0003 | +0.0047 | gbdt / gbdt | 0.416 | 19,774 | 93 | 0.166 | 0.686 |
| mid | 20261129-p3-v4-mid-born-again-k15-s11 | +0.0005 | -0.0022 | +0.0031 | gbdt / gbdt | 0.932 | 62,174 | 259 | 0.228 | 1.304 |
| large | 20261129-p4-v4-large-distil-p3-s11 | +0.0034 | -0.0012 | +0.0079 | gbdt / gbdt | 0.367 | 2,454,558 | 9608 | 1.743 | 6.375 |

## Top nano runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| nano | 20261129-p5-v4-nano-distil-p1-s11 | +0.0025 | +0.0003 | +0.0047 | gbdt / gbdt | 0.416 | 19,774 | 93 | 0.166 | 0.686 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-p3-v4-mid-born-again-k15-s11 | +0.0005 | -0.0022 | +0.0031 | gbdt / gbdt | 0.932 | 62,174 | 259 | 0.228 | 1.304 |
| mid | 20261129-p2-v4-mid-born-again-k25-s11 | +0.0001 | -0.0023 | +0.0025 | gbdt / gbdt | 0.851 | 64,094 | 266 | 0.236 | 1.305 |
| mid | 20261129-p1-v4-mid-k9-batch2048-lr0003-s12 | -0.0049 | -0.0073 | -0.0025 | gbdt / gbdt | 0.036 | 61,022 | 254 | 0.188 | 1.206 |

## Top large runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| large | 20261129-p4-v4-large-distil-p3-s11 | +0.0034 | -0.0012 | +0.0079 | gbdt / gbdt | 0.367 | 2,454,558 | 9608 | 1.743 | 6.375 |
