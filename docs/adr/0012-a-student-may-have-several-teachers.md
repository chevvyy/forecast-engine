# ADR-0012: A distil job may name several teachers, and is read against the same student of one

**Status:** accepted (2026-12-01).

**Context.** The first ensemble measurements (ADR-0011) found one that helps by the rule fixed for them:
five seeds of the large d_model 256 recipe, +0.0071 against a mean member of +0.0055. Five models are not
a model a tier can serve, and one pruned model already scores the same, so the ensemble's possible use
is as a teacher: one student that learns from the average of several runs. A distil job could name one
teacher only.

**Decision.**
- `teacher:` in a job is one run id, as before, or a list of 2 to 8 different run ids. With a list, the
  distillation target of fold k is the mean, quantile by quantile, of the teachers' fold-k forecasts on
  fold k's TRAINING rows; loss, `distill_alpha`, early stopping and scoring are those of any distil job.
  With `init_from` it is a prune / finetune with several teachers.
- Every teacher in a list must be a finished (`ok`) run of the SAME evaluation version with its result in
  `results/`, the same `data_hash` as the job computes, and one checkpoint per fold on the machine: the
  checks of an ensemble member (`run_job._members`, `_same_rows`; leakage-marked test). A teacher of
  another version or other bars may have been fitted on rows that are validation rows here. A job with
  ONE teacher is unchanged, in its checks too (its forecasts reach `fit` bit for bit as before).
- The result is an ordinary run (`status: ok`, checkpoints, every board, can be a champion, parent or
  teacher). Its configuration (`leaderboard.config_key`, `worker.signature`) contains the list as
  written, so seeds of one teacher set must name it in one order. No `eval.version` change: rows, folds,
  inputs, baselines and metrics are untouched.
- Workers never invent a teacher list. A run that has one keeps it through seed re-runs, mutations and
  prunes (`worker.recipe`, `rerun`), if every teacher is a finished run of the version on that machine,
  and a queued job waits for a machine that holds all of them (`worker.runnable`).
- Reading rule, fixed before the first real run. A student of several teachers is compared with THE SAME
  student recipe taught by one of those teachers: seed means over at least 3 seeds each, and "better"
  only if the difference is outside the tier's margin on the board (`leaderboard.promoted`). Beating the
  baseline, or beating one seed of the single-teacher student, shows nothing: the single-teacher student
  already does the first. The teacher set is all seeds of one configuration, named before the job runs.
  Seeds of a prune that share one parent run are a teacher set only if their ensemble helps by ADR-0011.

**Consequences.**
- The teacher phase costs n forward passes over the training rows instead of one (seconds to a few
  minutes on the 539-symbol universe); training and the served model cost what one student costs.
- The averaged target is smoother than any one teacher's. Whether that helps a student is exactly what
  the rule above asks; a null is a likely outcome and is written down as one.
- Most seed runs exist only in `artifacts/` on the machine that trained them, so such a job can run only
  there until the teachers are committed.
