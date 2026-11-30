# Leaderboard

Evaluation version 4: 1 finished runs. All versions: 2256 runs recorded, 1065 failed, 1190 finished under other versions (not comparable, not shown).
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
| mid | 20261129-p1-v4-mid-k9-batch2048-lr0003-s12 | -0.0049 | -0.0073 | -0.0025 | gbdt / gbdt | 0.036 | 61,022 | 254 | 0.188 | 1.206 |

## Top mid runs

| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| mid | 20261129-p1-v4-mid-k9-batch2048-lr0003-s12 | -0.0049 | -0.0073 | -0.0025 | gbdt / gbdt | 0.036 | 61,022 | 254 | 0.188 | 1.206 |
