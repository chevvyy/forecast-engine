# ADR-0011: An ensemble is measured per fold across seeds, and it is a measurement, not a run

**Status:** accepted (2026-12-01).

**Context.** Every run trains one model per walk-forward fold. "Ensemble the fold models" (roadmap,
Phase 4) cannot be scored on the validation folds as it reads: the fold-k model was fitted on rows that
are the validation rows of fold k-1, so an average over folds would be scored on rows one of its members
has seen. Separately, the pinball loss is convex in the forecast: on every row the average of several
forecasts loses no more than the forecasts do on average, so "the ensemble beats its mean member" is
arithmetic and proves nothing.

**Decision.**
- A job with `ensemble: [run ids]` trains nothing. For each fold k it averages, quantile by quantile, the
  forecasts of the members' fold-k models on fold k's validation rows and scores that average like any
  model: same rows, same baselines, same DM tests. Every fold-k model was fitted on the same training
  block, which ends an embargo before those rows.
- A member must be a finished (`ok`) run of the SAME evaluation version with its result in `results/`,
  the same `data_hash` as the job computes, and one checkpoint per fold on the machine. A run of another
  version or of other bars has other folds and is refused (leakage-marked test).
- The result has `status: measured` and an `ensemble` block: every member scored alone on the same rows
  from its stored checkpoints, the mean member, the best member, the gain over the mean member and the
  difference to the best member with DM tests against it. It is on no ranking, saves no checkpoint and
  can be no champion, holder, parent or teacher. No `eval.version` change.
- Parameters, file size and forecast time are sums over the members, and `fits_tier` is asked of the sum:
  a device would have to hold and run all of them.
- Reading rule, fixed before the first real measurement (`leaderboard.ENSEMBLE_HELPS`): an ensemble
  "helps" if its score is above its mean member's by at least the tier's seed sd (nano and mid 0.002,
  large 0.001) AND not below its best member's. Members are all the seeds of one configuration, named
  before the job runs, never the best ones picked afterwards.

**Consequences.**
- What is measured is a seed ensemble of one recipe, at n times the cost of one model. Whether that is
  worth it against one model of n times the size is read against the holder of the tier the sum fits.
- An ensemble that helps is first of all a candidate teacher (one model distilled from several); a job
  with several teachers does not exist yet and is not part of this decision.
- The model served is still a run's last-fold model. Serving an ensemble, or averaging one run's fold
  models for live forecasts (all of them were fitted before the bar being forecast, so that is clean),
  cannot be scored on the validation folds and would have to be judged on the holdout: Dev's call.
- Stored checkpoints are float16, so a member scored here differs from its recorded score in the fifth
  decimal; the block carries both.
