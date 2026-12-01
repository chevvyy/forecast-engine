# ADR-0009: Minute-bar forecasts live inside one regular session

**Status:** accepted (2026-11-25 to 2026-11-27). Written down 2026-12-01. Applies ADR-0001 and ADR-0003 to
intraday bars.

**Context.** Dev asked for short-horizon forecasts. Minute bars break assumptions the daily path could
make silently: a bar's timestamp is its start, not the moment it is known; the bar grid has an overnight
gap, weekends, half-days and missing minutes; volatility has a strong shape over the session; and minutes
of one day share that day's volatility level, so neighbouring rows are far from independent.

**Decision.** The minute track is its own config (`configs/loop_minute.yaml`), version string and board,
with these rules:

- **Known time.** A bar's `t` is its start; a row is usable only from `t` + one bar (`Dataset.known`).
- **One session, one unbroken grid.** A row exists only if its whole input window and all its label bars
  sit on consecutive bars of one regular session (09:30 to 16:00 New York; 09:30 to 13:00 on a scheduled
  early close, from a table in `forecast/data/calendar.py`, published in advance and so not look-ahead).
  Nothing crosses the overnight gap, a weekend or a missing minute. With lookback 120 and horizons up to
  60 bars that leaves 211 forecast times per symbol and full day, 11:29 to 14:59.
- **Embargo and DM lag of one session of forecast times (211).** The daily 5-bar embargo would leave
  training and validation rows inside the same day. The Newey-West lag of the DM test is 211 as well:
  label overlap needs 60, the rest covers within-day correlation of losses.
- **The clock is an input and a baseline.** Rows carry the share of the session elapsed (and its square
  term), computed from the clock alone; volatility and returns are scored against time-of-day baselines
  too (ADR-0006). Without that, part of the "skill" was knowing what time it is: about a quarter of the
  first minute score.
- **Raw bars, pinned adjustment.** Minute bars are stored unadjusted per symbol and month and adjusted on
  load with factors frozen at the pin (ADR-0008), because provider-adjusted months go stale at the next
  split or dividend.
- **Workers.** Only a worker with data keys draws minute jobs, a fixed share of its self-invented jobs
  (`search.tracks`), from the minute track's own holders and grid.

**Consequences.**
- No forecast in the first 119 minutes of a session or its last 60, and a symbol with scattered missing
  minutes loses many rows. The open and the close, where much of the day's movement happens, are outside
  the model on purpose until someone builds a path for them.
- Trailing statistics (the rv20 scale, the volume z-score, HAR regressors) still run across sessions.
- The universe is 10 liquid symbols from 2026-06-01, all bars in memory. A larger minute universe needs
  out-of-core windows first (backlog, minute bars b2b item 4).
- Unscheduled closures are not handled, and dates beyond the calendar table are treated as full days; a
  test keeps the pins inside the table and fails if a pinned window ever contains an early close without
  a version bump.
- Results net of a per-trade cost are not reported: that needs a trading rule, which the loop's standing
  rules exclude. On the minute track the honest reading so far is "a volatility forecaster": return skill
  against the scaled baseline is about zero.
