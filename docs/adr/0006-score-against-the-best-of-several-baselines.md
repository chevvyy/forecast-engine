# ADR-0006: A score is skill against the best of several fitted baselines, LightGBM among them

**Status:** accepted (2026-11-29, `eval.version` 3 / `minute-3`). Written down 2026-12-01. Refines ADR-0001.

**Context.** ADR-0001 says every metric is reported relative to baselines. Up to version 2 the loop scored
returns against unconditional quantiles and volatility against the better of unconditional and HAR. Two
things made those scores too kind. (1) Returns are scaled by trailing volatility, so a model earned "return
skill" by forecasting volatility better than the scale did, with no directional skill at all. (2) The
scaffold's "first real model", a gradient-boosted tree on tabular features, was never fitted, so nobody knew
whether a network beat the obvious cheap competitor. Measured for information before the switch
(2026-11-29): against a volatility-scaled return baseline a little over half of the daily return skill was
left and none of the minute track's; LightGBM was harder still on both targets.

**Decision.** Each target is scored against the candidate baseline with the lowest mean validation loss on
the same folds and rows as the model:

- returns: unconditional quantiles, quantiles rescaled by the HAR volatility forecast
  (`baselines.HarScaledReturn`; intraday also the time-of-day version), LightGBM;
- volatility: unconditional, HAR (intraday also HAR with a time-of-day level, `baselines.HarTod`), LightGBM.

`score` = mean of return skill and volatility skill, each `1 - model pinball / best-baseline pinball`. A
result names the winners (`ret_baseline`, `vol_baseline`) and carries every candidate's loss in `pinball`,
so a reader can recompute skill against any of them. LightGBM (`models/gbdt.py`: one booster per horizon,
target and quantile, pinball objective, early-stopped on the purged early-stopping slice, inputs that do
not depend on the lookback) is fitted once per machine and track in a child process and cached. Because it
is part of the score, a job on a machine that cannot have it fails before training instead of reporting a
score against the easier candidates. The candidate set is fixed per `eval.version` (ADR-0008); changing it
is a version bump.

**Consequences.**
- Scores of version 3 are about a tenth of version 2's for the same model and must never be set beside
  them. Pinball *losses* stay comparable across versions that share bars, folds and labels.
- "Beats the baseline" now means "beats LightGBM" on the daily track (it wins both targets there) and
  "beats HAR-time-of-day-scaled / LightGBM" on the minute track. Edges are small (order +0.005) and most
  return skill is not significant by the DM test; a null result is the common result.
- The best baseline is picked on the validation rows it is scored on. That favours the baseline, on
  purpose: the bias runs against the model, never for it.
- Each machine fits its own LightGBM. Identical losses across machines are expected and checked per cycle
  (one `pinball.ret_gbdt` / `vol_gbdt` pair per version); if two machines ever differ, their runs are not
  compared and the cached losses get committed instead.
- New dependency: `lightgbm`. Side inputs given to the networks are given to LightGBM as features too, so
  the comparison stays one of models, not of information.
