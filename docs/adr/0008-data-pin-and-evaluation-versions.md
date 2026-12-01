# ADR-0008: Bars are pinned, and anything that changes what a score means gets a new evaluation version

**Status:** accepted (2026-11-26). Written down 2026-12-01. Builds on ADR-0003 and ADR-0005.

**Context.** Scores on the `loop` branch are compared across days and, potentially, across machines. Folds
are fractions of the available bars, so every new daily bar moved every fold and the holdout under a
running comparison. A provider-side adjustment (split, dividend) could change old bars after the fact. And
the evaluation itself changed several times (universe, baselines, side inputs); scores measured under
different protocols were sitting in one results folder.

**Decision.**
- `data.end` in each track's config is the last bar any job may load. Cached files are not refetched past
  it; minute bars are stored raw and adjusted on load with factors frozen at the pin. Every result carries
  a `data_hash` and a `symbols` count.
- `eval.version` names the protocol: bars, folds, labels, inputs, baseline candidates, metrics. A change to
  any of them, including moving `data.end`, bumps the version **in the same commit**. Champions, holders,
  worker proposals and boards are per version, so old scores stop competing by construction. Result files
  are never edited or deleted; a closed version keeps its final board (`experiments/LEADERBOARD_v<n>.md`).
- A version number names one protocol for ever. A number that was used is not reused for another protocol
  (version 4, cross-sectional inputs, was closed after 5 runs; the next change is 5). Going back to an
  earlier protocol exactly, bit for bit, reopens that version with its runs.
- Daily versions are integers, minute versions strings (`minute-3`), so the tracks cannot collide. Daily
  and minute scores are never compared.
- The final holdout (`eval.holdout_frac`, the most recent slice) is outside all of this: no job, script or
  analysis in the loop builds rows from it. It can be spent once, on Dev's word.
- Additive measurements that no score uses (`gpu_util`, `ret_fair`, phase minutes, int8 measurements) do
  not bump the version; the test is that a CPU dry run reproduces every earlier field bit for bit.

**Consequences.**
- Within a version every `ok` result should show one data hash, one symbol count and one LightGBM loss
  pair; the planner checks this each cycle and does not compare runs that differ.
- A bump is expensive: every score retires and the teacher / parent chains must be re-run, because the
  worker only builds on finished runs of the current version. Changes are therefore batched (version 3
  introduced both harder baselines at once), and a round of new inputs needs a reason.
- The models never see bars after the pin. Forecasts for today from a pinned champion are stale by design;
  moving the pin is a deliberate act, not a side effect of time passing.
- The universe is today's index members applied to the past (survivorship bias); every result says so in
  `universe`. The pin does not cure that.

**History.** 1 = 35 symbols. 2 = 539 symbols, data to 2026-11-25. 3 = harder baselines (ADR-0006), live.
4 = cross-sectional inputs, closed (the networks got worse). `minute-1` = first real minute bars;
`minute-2` = time-of-day inputs and baseline; `minute-3` = harder baselines, live. Details and dates:
`loop/PLANNER.md`, "Data pin and evaluation versions".
