# Job queue

One YAML file per job. `queued/` -> `running/` (claimed by a worker) -> `done/`, with the outcome in
`results/<id>.json`. Workers invent their own jobs when `queued/` is empty, so this folder is for
experiments someone specifically wants.

```yaml
id: 20261125-champ-seed2        # unique; also the artifact folder name
tier: nano | mid | large        # budget the run must fit (configs/loop.yaml -> tiers)
config: loop_minute             # optional track: configs/<name>.yaml instead of configs/loop.yaml (daily).
                                # Each track has its own eval.version, champions and leaderboard file.
kind: train | distill | prune   # label only; behaviour comes from the fields below
model: {d_model: 48, kernel: 15}   # overrides on top of the tier preset
                                   # heads: 4 = self-attention over the patch tokens instead of the
                                   # depthwise convolutions (ADR-0010; d_model must be a multiple of it,
                                   # kernel is then unused). Absent = convolutions. Workers never add it
train: {lr: 0.003}                 # overrides on top of configs/loop.yaml -> train
                                   # evals_per_epoch: 4 scores the early-stopping slice 4 times per epoch
                                   # (default: once, at its end); patience stays a number of epochs
teacher: <run id>               # distil from this run's fold models (needs its artifacts)
                                # teacher: [<run id>, <run id>] = several teachers (ADR-0012): the student
                                # learns from the mean of their fold-k quantile forecasts on fold k's
                                # training rows. 2 to 8 finished runs of THIS evaluation version and the
                                # same bars, checkpoints on the machine. An ordinary run on every board;
                                # its configuration is the list as written, so keep the order across seeds
init_from: <run id>             # start from this run's weights (prune / finetune); the job then has
                                # the parent's model shape and lookback, whatever `model:` says
sparsity: 0.5                   # with init_from: magnitude-prune this share, then finetune
width: 16                       # with init_from, instead of sparsity: structured pruning. Whole channels are
                                # removed until d_model = width (below the parent's), then finetuned. The run is
                                # an ordinary dense model of that width: smaller file, faster forecast
quantize: static | dynamic      # with init_from, and nothing else: no training. Scores the int8 version of
                                # the parent's fold models on the same validation rows (CPU, onnxruntime)
                                # next to the float ones. Result has `status: measured`, a `quantize`
                                # block, and never competes on a board
ensemble: [<run id>, <run id>]  # with nothing else: no training. Fold by fold, the mean of the quantile forecasts
                                # of these finished runs' fold models (2 to 8 runs of THIS evaluation version,
                                # same bars, checkpoints on the machine), scored on the same validation rows.
                                # Result has `status: measured`, an `ensemble` block (each member alone, the
                                # mean member, the gain), sizes summed over the members; never on a board
                                # (ADR-0011: name all seeds of one configuration, not the best ones)
seed: 1337
max_minutes: 20                 # wall-clock budget across all folds
min_vram_gb: 2                  # skip on machines with less free VRAM right now
```

A file here that is not a job a worker can read (not YAML, not a mapping, no `id` or `tier`, or a field
above of the wrong kind, e.g. `seed: eleven` or an `id` that is not a plain file name) is skipped by every
worker and stays in `queued/`; `python -m forecast.loop.health` names it and says which field
(`forecast.loop.jobfile`, since 2026-12-03). An empty value (`teacher:` with nothing after it) counts as
left out, except for `seed`, `max_minutes` and `min_vram_gb`, which need a number if they are written.

Write `origin: planner` into a job you queue here (a worker writes `origin: worker` into the jobs it invents, and
`note:` is free text for why the job exists and how its result is to be read). Nothing runs differently for it, but
the board's table of runs since the last cycle sorts by it, and a queued job without it is counted there as `other`
(r1 to r4 of 2026-12-05 were).

Artifacts of non-champion runs stay on the machine that trained them (`artifacts/`, git-ignored).
A run that becomes its tier's champion has its fold checkpoints and ONNX file committed to `models/<id>/`.

## Seeds

A job with a seed is a repeatable run on the machine that ran it: on 2026-12-03 three minute nano jobs
(i3 to i5) were run again on pc-5070ti, unchanged and with their first seeds, and each gave its first
run's losses to the last recorded digit. So two runs that differ in one setting and share a seed differ
because of that setting (plus whatever the setting does to the random stream), and running the same job
with the same seed again buys nothing. Measured on one machine, one tier and one track; not checked
across machines or on the large tier.
