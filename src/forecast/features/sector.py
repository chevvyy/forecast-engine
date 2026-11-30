"""Sector context without a sector table.

The backlog asks for "sector-ETF context per stock". A symbol -> sector table for 539 symbols would
have to come from a checkable source, and a table of TODAY's sectors applied to 2016 is itself a small
look-ahead (companies are reclassified). So the sector is read off the bars instead: at every bar, the
symbol's sector ETF is the one of the Select Sector SPDR funds in the universe (``SECTOR_ETFS``, all of
them in ``configs/loop.yaml`` -> ``data.symbols``) whose returns were most correlated with the
symbol's own over the last ``WINDOW`` bars. That choice uses bars <= i only and may change over time.

Columns (``TAB_SECTOR``), all float32, for bar i of a symbol:
  sec_corr       that trailing correlation (how much of a sector name the symbol currently is)
  sec_ret_1      the chosen ETF's last return, in units of the ETF's own rv20
  sec_ret_5      its trailing 5-bar return, same units (per sqrt(5))
  sec_rv_ratio   its log(rv5 / rv20): is the sector's volatility rising
  sec_rel_5      the symbol's vol-scaled trailing 5-bar return minus the ETF's: ahead of or behind its sector
  sec_rel_20     the same over 20 bars
All zeros where no ETF has ``WINDOW`` consecutive bars in common with the symbol up to bar i (the
start of a history, or before an ETF existed: XLC lists in 2018). A sector ETF is never its own
sector: it gets the most similar other one.

Causality: every quantity is trailing in the symbol's and the ETF's own bars, and an ETF's bar is
matched to the symbol's bar with the same timestamp, so the row reads nothing later than its own bar
(``tests/test_sector.py``, leakage-marked). Not switched on in any config: new inputs go with an
``eval.version`` bump (``loop/PLANNER.md``).
"""
from __future__ import annotations

import numpy as np

SECTOR_ETFS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
TAB_SECTOR = ["sec_corr", "sec_ret_1", "sec_ret_5", "sec_rv_ratio", "sec_rel_5", "sec_rel_20"]
WINDOW = 60            # bars of the trailing correlation; equals features.build.WARMUP
EPS = 1e-12


def trailing(r: np.ndarray, rv20: np.ndarray, w: int) -> np.ndarray:
    """Sum of the last ``w`` returns (fewer at the start) in units of trailing volatility."""
    cs = np.concatenate([[0.0], np.cumsum(r)])
    pos = np.arange(1, len(r) + 1)
    return (cs[pos] - cs[np.maximum(pos - w, 0)]) / (rv20 * np.sqrt(float(w)))


class EtfTable:
    """Per-bar trailing statistics of each sector ETF on the union of their timestamps; NaN where an
    ETF has no bar. ``add`` one ETF at a time, then ``at(tsec)`` gives the rows for a symbol's bars."""

    FIELDS = ("r", "z1", "z5", "z20", "rv_ratio")

    def __init__(self) -> None:
        self.names: list[str] = []
        self._t: list[np.ndarray] = []
        self._v: list[np.ndarray] = []
        self._grid: np.ndarray | None = None
        self._table: np.ndarray | None = None      # [len(grid), E, len(FIELDS)]

    def add(self, name: str, tsec: np.ndarray, r: np.ndarray, rv20: np.ndarray, log_rv5_rv20: np.ndarray) -> None:
        self.names.append(name)
        self._t.append(np.asarray(tsec, dtype=np.int64))
        self._v.append(np.stack([r, trailing(r, rv20, 1), trailing(r, rv20, 5), trailing(r, rv20, 20),
                                 log_rv5_rv20], axis=1))
        self._table = None

    def at(self, tsec: np.ndarray) -> np.ndarray:
        """[len(tsec), E, len(FIELDS)] float64: each ETF's statistics at the bar with the same timestamp."""
        if self._table is None:
            self._grid = np.unique(np.concatenate(self._t))
            self._table = np.full((len(self._grid), len(self.names), len(self.FIELDS)), np.nan)
            for e, (t, v) in enumerate(zip(self._t, self._v, strict=True)):
                self._table[np.searchsorted(self._grid, t), e] = v
        pos = np.minimum(np.searchsorted(self._grid, tsec), len(self._grid) - 1)
        out = self._table[pos].copy()
        out[self._grid[pos] != tsec] = np.nan
        return out


def _window_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Sum over the last ``w`` rows including the current one, along axis 0 (fewer rows at the start)."""
    cs = np.concatenate([np.zeros((1, *a.shape[1:])), np.cumsum(a, axis=0)])
    pos = np.arange(1, len(a) + 1)
    return cs[pos] - cs[np.maximum(pos - w, 0)]


def sector_inputs(tsec: np.ndarray, r: np.ndarray, rv20: np.ndarray, table: EtfTable,
                  own: str | None = None) -> np.ndarray:
    """``TAB_SECTOR`` for every bar of one symbol, [n, 6] float32. ``own`` is the symbol's name: if it
    is one of the ETFs it is not a candidate for itself."""
    n = len(r)
    out = np.zeros((n, len(TAB_SECTOR)), np.float32)
    if not table.names or n == 0:
        return out
    etf = table.at(tsec)                                   # [n, E, F]
    y = etf[..., 0]
    ok = np.isfinite(y)
    y0 = np.where(ok, y, 0.0)
    x = r[:, None]
    full = _window_sum(ok.astype(np.float64), WINDOW) >= WINDOW - 0.5   # all WINDOW bars in common
    sx, sy = _window_sum(np.broadcast_to(x, y.shape) * 1.0, WINDOW), _window_sum(y0, WINDOW)
    sxx, syy = _window_sum(np.broadcast_to(x * x, y.shape) * 1.0, WINDOW), _window_sum(y0 * y0, WINDOW)
    sxy = _window_sum(x * y0, WINDOW)
    cov = sxy - sx * sy / WINDOW
    var = np.maximum(sxx - sx * sx / WINDOW, 0.0) * np.maximum(syy - sy * sy / WINDOW, 0.0)
    corr = np.where(full & (var > EPS * EPS), cov / np.sqrt(np.maximum(var, EPS * EPS)), -np.inf)
    if own in table.names:
        corr[:, table.names.index(own)] = -np.inf
    best = np.argmax(corr, axis=1)
    rows = np.arange(n)
    c = corr[rows, best]
    have = np.isfinite(c)
    z1, z5, z20, ratio = (etf[rows, best, k] for k in (1, 2, 3, 4))
    cols = np.stack([np.clip(c, -1.0, 1.0), z1, z5, ratio,
                     trailing(r, rv20, 5) - z5, trailing(r, rv20, 20) - z20], axis=1)
    out[have] = np.clip(np.nan_to_num(cols[have]), -8.0, 8.0).astype(np.float32)
    return out
