"""Read-only forecasts from the committed tier champions (the logic behind ``serving/api.py``).

For one track (``configs/<name>.yaml``) this loads, per tier, the best finished run of the track's
current ``eval.version`` whose ONNX file is committed under ``models/<id>/``, and answers one question:
what does that model say at a symbol's LAST bar? Nothing here trains, scores or writes.

What a forecast is. The model's outputs are in units of trailing volatility (``features.build``); they
are turned back into
  return      quantiles of the log return over the next h bars,
  volatility  quantiles of the realized volatility over the next h bars (root of the sum of squared
              bar returns, not annualised),
by multiplying with rv20 * sqrt(h) at the last bar. Never a price (ADR-0001): ``last_close`` is passed
along as a reference so a client can draw a band ``last_close * exp(q)`` if it wants one.

Inputs are built by ``latest_inputs`` with the same per-bar code as training (``features.build.
symbol_arrays``); ``tests/test_serving.py`` checks that for a bar that is a training row they are
bit-identical to that row. They use bars up to and including the last one, so the forecast may be used
from ``known_from`` = last bar's time + one bar, as in training.

The final holdout. A forecast is made at the last bar only and there is no way to ask for an earlier
date: the label bars of that forecast do not exist yet, so nothing here can be scored against the
holdout slice, and no label is ever built. The quoted validation metrics are those of the loop's purged
walk-forward folds, taken from the run's result file.

No torch: the champions run through onnxruntime, so a serving image needs numpy, polars, pyyaml and
onnxruntime (and fastapi / uvicorn for the HTTP layer) only.
"""
from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from forecast.features.build import TAB, TAB_TOD, WARMUP, _returns, grid_runs, symbol_arrays, time_of_day
from forecast.loop.leaderboard import INT8_HOLDS, TIERS, champions, configurations, load_results
from forecast.serving.quantize import INT8_FILE, kept_int8
from forecast.utils.common import DAY, REPO, interval_seconds

DISCLAIMER = "Research output of an experimental model. Not investment advice."
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,11}")


class NotServedError(LookupError):
    """The symbol, tier or model asked for is not something this server has."""


class NoForecastError(RuntimeError):
    """The symbol is known but no forecast can be made at its last bar (too little history, or on
    intraday bars a window that would cross a session open or a missing bar)."""


def track_cfg(repo: Path, name: str) -> dict:
    """``configs/<name>.yaml`` (same rule as ``run_job.load_cfg``, which would pull in torch)."""
    if not re.fullmatch(r"[a-z0-9_]{1,40}", str(name)):
        raise ValueError(f"not a config name: {name!r}")
    return yaml.safe_load((repo / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def bar_seconds_of(data_cfg: dict) -> int | None:
    """Bar length for intraday data, None for daily bars (same rule as ``run_job.bar_seconds``)."""
    default = "1m" if data_cfg.get("source") == "alpaca" else "1d"
    sec = interval_seconds(str(data_cfg.get("interval", default)))
    return sec if sec < DAY else None


def latest_inputs(bars: pl.DataFrame, symbol: str, lookback: int, benchmark: str = "SPY",
                  first_index: int = 0, bar_seconds: int | None = None) -> dict:
    """The model inputs at ``symbol``'s last bar, built from bars up to and including it.

    ``x`` [C, lookback] and ``tab`` are what ``features.build.build`` gives the row of that bar (same
    arguments), except that a row there also needs label bars after it and this needs none. The same
    history rules apply: more than ``max(WARMUP, lookback - 1, first_index)`` bars before it, and on
    intraday bars ``max(lookback, first_index + 1)`` bars on one unbroken grid ending at it.
    Cross-sectional and sector inputs are not built here (both are off in every config)."""
    d = bars.filter(pl.col("symbol") == symbol).sort("t")
    if not d.height:
        raise NotServedError(f"no bars for {symbol}")
    intraday = bar_seconds is not None
    bench = bars.filter(pl.col("symbol") == benchmark).sort("t")
    if bench.height:
        bt = bench["t"].dt.epoch("s").to_numpy()
        br = _returns(bench["open"].to_numpy(), bench["close"].to_numpy(),
                      grid_runs(bt, bar_seconds) == 1 if intraday else None)
        d = d.join(pl.DataFrame({"t": bench["t"], "mkt_ret": br}), on="t", how="left")
        d = d.with_columns(pl.col("mkt_ret").fill_null(0.0))
    else:
        d = d.with_columns(pl.lit(0.0).alias("mkt_ret"))
    n = d.height
    i = n - 1
    first = max(WARMUP, lookback - 1, first_index)
    if i < first:
        raise NoForecastError(f"{symbol} has {n} bars, a forecast needs {first + 1}")
    tsec = d["t"].dt.epoch("s").to_numpy()
    run = grid_runs(tsec, bar_seconds) if intraday else None
    if run is not None and run[i] < max(lookback, first_index + 1):
        raise NoForecastError(f"{symbol}: only {int(run[i])} bars since the session open or the last missing bar, "
                         f"a forecast needs {max(lookback, first_index + 1)}")
    close = d["close"].to_numpy()
    ch, tab, _, rv20 = symbol_arrays(
        d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), close,
        d["volume"].to_numpy(), d["mkt_ret"].to_numpy(), brk=None if run is None else run == 1)
    x = np.ascontiguousarray(ch.astype(np.float32)[i - lookback + 1:i + 1].T)
    side = tab[i].astype(np.float32)
    known = int(tsec[i]) + (bar_seconds or DAY)
    names = tuple(TAB)
    if intraday:
        tod = time_of_day(np.array([known]))
        side = np.concatenate([side, np.array([tod[0], (2.0 * tod[0] - 1.0) ** 2]).astype(np.float32)])
        names = (*TAB, *TAB_TOD)
    return {"x": x, "tab": side, "tab_names": names, "t": int(tsec[i]), "known": known,
            "scale": float(np.float32(rv20[i])), "last_close": float(close[i])}


def _num(v: object) -> float | None:
    """A finite number or None: result files are worker-written data, nothing in them is trusted to
    be the type it should be."""
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) else None


def _cover(v: object) -> list | None:
    if not isinstance(v, list) or not all(isinstance(row, list) and len(row) == 2 for row in v):
        return None
    return [[_num(c) for c in row] for row in v]


def _iso(sec: int) -> str:
    return datetime.fromtimestamp(int(sec), tz=UTC).isoformat()


def validation(r: dict, results: list[dict], version: int | str) -> dict:
    """What the loop measured for run ``r`` on its purged walk-forward validation folds, as plain
    numbers, with the two facts a reader needs to weigh them: how many runs the champion was picked
    from on those same folds, and what its configuration scores on average over seeds (if known)."""
    dm = r.get("dm") if isinstance(r.get("dm"), dict) else {}
    out = {
        "score": _num(r.get("score")), "skill_return": _num(r.get("skill_ret")),
        "skill_volatility": _num(r.get("skill_vol")),
        "baseline_return": str(r.get("ret_baseline", "unconditional"))[:40],
        "baseline_volatility": str(r.get("vol_baseline", "har"))[:40],
        # ``dm`` holds [statistic, p] per test (Diebold-Mariano against the scored baselines)
        "dm_p": {k: _num(dm[k][1]) if isinstance(dm.get(k), list) and len(dm[k]) == 2 else None
                 for k in ("all", "ret", "vol")},
        "rank_ic_h1": _num(r.get("rank_ic_h1")),
        # share of validation labels inside the 10%-90% band, per horizon: [return, volatility]
        "coverage_80": _cover(r.get("coverage_80")),
        "eval_version": version,
        "runs_selected_from": sum(1 for o in results if o.get("status") == "ok" and o.get("eval_version", 1) == version),
        "how_to_read": "skill = 1 - model pinball loss / loss of the best baseline, on purged walk-forward "
                       "validation folds; positive is better than the baseline. The champion is the best of "
                       "runs_selected_from runs on those same folds, so its own score is biased upward; "
                       "seed_mean is what its configuration scores on average. The final holdout was not used.",
    }
    for c in configurations(results, version):
        if any(run.get("id") == r.get("id") for run in c["runs"]):
            out["seed_mean"] = {"score": _num(c["mean"]), "sd": _num(c["sd"]), "seeds": int(c["n"])}
            job = r.get("job") if isinstance(r.get("job"), dict) else {}
            if job.get("init_from"):
                # a prune or finetune: its seeds all start from one parent run's weights
                out["seed_mean"]["note"] = "seeds share one parent run's weights, so this is one draw, not " \
                                           "independent seeds; sd understates the noise"
            break
    return out


def _int8_block(m: dict, limit: float) -> dict:
    """What quantisation cost, from the measured result ``m`` (``run_job._int8_record``): the float
    model's score on the same rows, the change (int8 minus float; ``*_loss`` relative, positive = int8
    is worse), and the limit the change was held against."""
    q = m.get("quantize") if isinstance(m.get("quantize"), dict) else {}
    fl, chg = (q.get(k) if isinstance(q.get(k), dict) else {} for k in ("float", "change"))
    return {"measurement": str(m.get("id", ""))[:121], "method": "static", "float_score": _num(fl.get("score")),
            "change_score": _num(chg.get("score")), "limit": limit,
            "change_return_loss": _num(chg.get("ret_loss")), "change_volatility_loss": _num(chg.get("vol_loss")),
            "file_bytes": _num(m.get("onnx_bytes")), "float_file_bytes": _num(fl.get("onnx_bytes")),
            "how_to_read": "this is the run's model quantised to int8; validation above is the int8 model's own, "
                           "scored on the same validation rows as the float model; no seed_mean (that is the "
                           "float configuration's)"}


class Forecaster:
    """Tier champions of one track, ready to forecast. ``bars`` is a function returning the track's bars
    (columns symbol, t, open, high, low, close, volume); the default is the loop's own pinned loader, so
    out of the box every forecast is as of ``data.end``. Bars are loaded on first use and kept until
    ``reload()``; where newer bars come from is the deployment's business, not this module's.

    ``int8=True`` serves a champion's int8 file (``models/<run>/model.int8.onnx``) where one is committed
    and its measurement holds (``serving.quantize.kept_int8``): the same champion, quantised, scored by a
    ``quantize`` job on the same validation rows. The quoted validation metrics are then that
    measurement's (the int8 model's own losses), each model says its ``precision``, and an ``int8`` block
    names the measurement and what quantisation cost. A tier without such a file is served in float and
    says so. Off by default, and then every response is exactly what it was before this option."""

    def __init__(self, repo: Path = REPO, config: str = "loop", bars: Callable[[], pl.DataFrame] | None = None,
                 cfg: dict | None = None, int8: bool = False):
        import onnxruntime as ort

        self.repo, self.config = Path(repo), config
        self.cfg = cfg or track_cfg(self.repo, config)
        feats = self.cfg.get("features") or {}
        if feats.get("cross_section") or feats.get("sector"):
            raise NotImplementedError("serving builds the per-symbol inputs only: features.cross_section / "
                                      "features.sector are on in this config")
        self.version = self.cfg["eval"].get("version", 1)
        self.bar_seconds = bar_seconds_of(self.cfg["data"])
        self.horizons = [int(h) for h in self.cfg["task"]["horizons"]]
        self.quantiles = [float(q) for q in self.cfg["task"]["quantiles"]]
        self._loader = bars or self._pinned_bars
        self._bars: pl.DataFrame | None = None
        self._lock = threading.Lock()
        results = load_results(self.repo)
        n_tab = len(TAB) + (len(TAB_TOD) if self.bar_seconds else 0)
        self.models: dict[str, dict] = {}
        # What a model says about itself in /models and /forecast.
        self._shown = ("run", "lookback", "params", "finished", "validation") + (("precision", "int8") if int8 else ())
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        for tier, r in champions(results, self.version).items():
            rid = str(r.get("id", ""))
            path = self.repo / "models" / rid / "model.onnx"
            if tier not in TIERS or not RUN_ID.fullmatch(rid) or not path.is_file():
                continue   # only champions' files are committed; a tier without one is simply not served
            m8 = kept_int8(path.parent, rid, tier, results, self.version, INT8_HOLDS[tier]) if int8 else None
            if m8 is not None:
                path = path.parent / INT8_FILE
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            shapes = {i.name: i.shape for i in sess.get_inputs()}
            out = sess.get_outputs()[0].shape
            if shapes["tab"][1] != n_tab or list(out[1:]) != [len(self.horizons), 2, len(self.quantiles)]:
                continue   # a model of another input or output layout cannot be fed this track's rows
            self.models[tier] = {"run": rid, "session": sess, "lookback": int(shapes["x"][2]),
                                 "params": _num(r.get("params")), "finished": str(r.get("finished", ""))[:40],
                                 "validation": validation(m8 if m8 is not None else r, results, self.version),
                                 "precision": "int8" if m8 is not None else "float32",
                                 "int8": None if m8 is None else _int8_block(m8, INT8_HOLDS[tier])}

    def _pinned_bars(self) -> pl.DataFrame:
        from forecast.data.sources import load_bars

        return load_bars(self.cfg["data"])

    def bars(self) -> pl.DataFrame:
        with self._lock:
            if self._bars is None:
                self._bars = self._loader()
            return self._bars

    def reload(self) -> None:
        with self._lock:
            self._bars = None

    def describe(self) -> dict:
        """The track and its served models, without touching any bars."""
        return {"track": self.config, "eval_version": self.version, "bar_seconds": self.bar_seconds or DAY,
                "horizons_bars": self.horizons, "quantiles": self.quantiles,
                "models": {t: {k: m[k] for k in self._shown} for t, m in self.models.items()},
                "disclaimer": DISCLAIMER}

    def forecast(self, symbol: str, tier: str = "nano") -> dict:
        symbol = str(symbol).upper()
        if not SYMBOL.fullmatch(symbol):
            raise NotServedError("not a symbol")
        if tier not in self.models:
            raise NotServedError(f"no served model for tier {tier!r} (have: {sorted(self.models)})")
        m = self.models[tier]
        inp = latest_inputs(self.bars(), symbol, m["lookback"], self.cfg["data"].get("benchmark", "SPY"),
                            first_index=int(self.cfg["task"]["max_lookback"]) - 1, bar_seconds=self.bar_seconds)
        q = m["session"].run(None, {"x": inp["x"][None], "tab": inp["tab"][None]})[0][0].astype(np.float64)
        if not np.isfinite(q).all():
            raise NoForecastError(f"{symbol}: the model returned a non-finite forecast")
        horizons = []
        for hi, h in enumerate(self.horizons):
            sc = inp["scale"] * math.sqrt(h)
            horizons.append({"bars": h, "return": (q[hi, 0] * sc).tolist(),
                             "volatility": (np.exp(q[hi, 1]) * sc).tolist()})
        return {"symbol": symbol, "tier": tier, "track": self.config, "as_of": _iso(inp["t"]),
                "known_from": _iso(inp["known"]), "bar_seconds": self.bar_seconds or DAY,
                "last_close": inp["last_close"], "quantiles": self.quantiles, "horizons": horizons,
                "units": {"return": "log return over the next `bars` bars",
                          "volatility": "realized volatility over the next `bars` bars: root of the sum of "
                                        "squared bar log returns, not annualised"},
                "model": {k: m[k] for k in self._shown},
                "disclaimer": DISCLAIMER}
