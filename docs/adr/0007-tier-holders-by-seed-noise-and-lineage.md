# ADR-0007: A tier is held by a configuration confirmed across seeds, not by the best single run

**Status:** accepted (2026-11-27; lineage values 2026-11-29). Written down 2026-12-01.

**Context.** The search runs hundreds of configurations on the same validation folds. One seed moves a
score by about as much as most configurations differ, so the best single run of a tier (the "champion") is
the luckiest seed of everything tried: its own score overstated its configuration by about 0.009 on the
first measurement. Workers mutated, distilled from and pruned that run, so the search climbed on luck. A
second effect appeared with pruning: the seeds of a prune share the parent run's weights, so their spread
is not seed noise and their mean carries the parent's luck. On 2026-11-29 a prune of the luckiest nano seed
took the tier that way.

**Decision.** Three derived notions, all computed from `results/` and never stored
(`forecast/loop/leaderboard.py`):

- **Champion** = best single run of a tier. It is displayed, its checkpoints are committed, and serving
  loads it. It is not evidence.
- **Configuration** = runs that share tier, model shape, training settings, teacher, parent and sparsity
  (`config_key`). The board ranks configurations by seed mean next to the single runs. A worker re-runs a
  new champion's configuration to `search.confirm_seeds` (3) seeds before mutating anything.
- **Holder** = the configuration the search starts from (`promoted`). A confirmed configuration takes a
  tier only if its value exceeds the holder's by more than
  `search.promote_z` (2) x noise x sqrt(1/n_new + 1/n_holder), with noise = the median seed sd of the
  tier's confirmed, independently trained configurations.

A configuration's value is its seed mean, except for a prune or finetune of one parent run
(`lineage_values`): the parent run's luck (its score minus its own configuration's value, followed back
along a chain) is taken off, it counts as one draw however many seeds it has, and its sd stays out of the
noise.

**Consequences.**
- "X is a step" may be written in the log only if X took the tier. A configuration with a higher value
  inside the margin is "not shown to be better"; more seeds on both sides are the only way to decide.
- The rule is a threshold, so it is order dependent: a configuration just inside the margin never takes
  over, and the next challenger must beat the holder, not it. A configuration whose third seed failed is
  never confirmed.
- z = 2 and the median (not pooled) sd are judgement calls: a configuration found by search has its lucky
  first run in its mean, and one unstable configuration should not set the bar for the stable ones.
- A second training round from several independent parents is several one-draw configurations, not one
  configuration of several draws, so a real small gain from a second round is never confirmed by this
  rule. Pooling by procedure and parent configuration would fix that; it has not been built.
- All of this is selection on validation folds. It removes seed luck, not the bias from the number of
  configurations tried; only the final holdout, used once, settles an edge (ADR-0003).
- Switch: `search.confirm_seeds: 1` turns the holder and the re-runs off (a config edit, no restart).
