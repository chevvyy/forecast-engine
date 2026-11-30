"""Sector context read off the bars (``features.sector``, ``build(..., sector=True)``)."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from forecast.data.sources import synthetic
from forecast.features.build import TAB, TAB_XS, build, symbol_arrays
from forecast.features.sector import SECTOR_ETFS, TAB_SECTOR, WINDOW, EtfTable, sector_inputs

H = [1, 5, 20]
SYMS = ["SPY", "XLK", "XLF", "XLE", "AAA", "BBB", "CCC", "DDD"]
COLS = ["open", "high", "low", "close", "volume"]
ROOT = Path(__file__).resolve().parents[1]


def _sec(ds) -> np.ndarray:
    return ds.tab[:, [ds.tab_names.index(c) for c in TAB_SECTOR]]


def _follow(bars: pl.DataFrame, sym: str, etf: str, noise_from: str) -> pl.DataFrame:
    """``sym`` gets ``etf``'s prices with a little of ``noise_from``'s moves mixed in."""
    e = bars.filter(pl.col("symbol") == etf).sort("t")
    z = bars.filter(pl.col("symbol") == noise_from).sort("t")
    mix = {c: e[c].to_numpy() * (z[c].to_numpy() / z[c].to_numpy()[0]) ** 0.1 for c in COLS[:4]}
    new = e.with_columns([pl.Series(c, v) for c, v in mix.items()]).with_columns(pl.lit(sym).alias("symbol"))
    return pl.concat([bars.filter(pl.col("symbol") != sym), new.select(bars.columns)])


def test_the_sector_is_the_etf_a_symbol_moves_with_and_never_itself():
    bars = _follow(synthetic(SYMS, 400, seed=3), "AAA", "XLE", "BBB")
    plain, ds = build(bars, H, 32), build(bars, H, 32, sector=True)
    assert ds.tab_names == (*TAB, *TAB_SECTOR) and plain.tab_names == tuple(TAB)
    for name in ("t", "t_end", "sym", "y", "scale"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(ds, name))
    np.testing.assert_array_equal(plain.tab, ds.tab[:, :len(TAB)])
    s = _sec(ds)
    assert np.isfinite(s).all() and np.abs(s).max() <= 8.0
    aaa = s[ds.sym == ds.symbols.index("AAA")]
    assert aaa[:, 0].min() > 0.9                               # it found XLE: correlation near 1
    assert np.abs(aaa[:, 4]).mean() < 0.5 * np.abs(s[ds.sym == ds.symbols.index("BBB"), 4]).mean()
    # XLE's own sector is not XLE (that would be correlation 1 and a relative return of exactly 0):
    # here it is AAA's twin... which is no ETF, so it gets one of the other two ETFs.
    xle = s[ds.sym == ds.symbols.index("XLE")]
    assert xle[:, 0].max() < 0.9 and np.abs(xle[:, 4]).max() > 0.0
    with pytest.raises(ValueError, match="needs at least one of"):
        build(synthetic(["SPY", "AAA", "BBB"], 400, seed=3), H, 32, sector=True)


def test_no_sector_before_an_etf_has_a_full_window_in_common_with_the_symbol():
    bars = synthetic(["SPY", "XLK", "AAA"], 300, seed=5)
    ts = bars["t"].unique().sort()
    late = bars.filter((pl.col("symbol") != "XLK") | (pl.col("t") >= ts[150]))     # the ETF lists later
    ds = build(late, H, 32, sector=True)
    a = ds.sym == ds.symbols.index("AAA")
    first_full = int(ts[150 + WINDOW - 1].timestamp())
    s = _sec(ds)[a]
    assert not s[ds.t[a] < first_full].any() and (s[ds.t[a] >= first_full][:, 0] != 0).all()
    # The pieces by hand: the correlation at the last bar is numpy's over the last WINDOW bars.
    d = {n: bars.filter(pl.col("symbol") == n).sort("t") for n in ("XLK", "AAA")}
    arr = {n: symbol_arrays(*(x[c].to_numpy() for c in COLS), np.zeros(x.height)) for n, x in d.items()}
    table = EtfTable()
    t = d["XLK"]["t"].dt.epoch("s").to_numpy()
    table.add("XLK", t, arr["XLK"][2], arr["XLK"][3], arr["XLK"][1][:, 0])
    out = sector_inputs(t, arr["AAA"][2], arr["AAA"][3], table, "AAA")
    want = np.corrcoef(arr["AAA"][2][-WINDOW:], arr["XLK"][2][-WINDOW:])[0, 1]
    np.testing.assert_allclose(out[-1, 0], want, atol=1e-5)


@pytest.mark.leakage
def test_sector_inputs_do_not_see_the_future():
    """Bars after the cut changed for every symbol, an ETF that stops trading at the cut, or the whole
    market ending there: every sector input at or before the cut is bit-identical."""
    bars = _follow(synthetic(SYMS, 420, seed=4), "AAA", "XLF", "CCC")
    ts = bars["t"].unique().sort()
    cut, cut_s = ts[280], int(ts[280].timestamp())
    full = build(bars, H, 32, cross_section_inputs=True, sector=True)
    assert full.tab_names == (*TAB, *TAB_XS, *TAB_SECTOR)
    keep = full.t <= cut_s
    assert keep.sum() > 500
    bad = bars.with_columns([pl.when(pl.col("t") > cut).then(pl.col(c) * 3.7).otherwise(pl.col(c)).alias(c)
                             for c in COLS])
    b = build(bad, H, 32, cross_section_inputs=True, sector=True)
    np.testing.assert_array_equal(full.tab[keep], b.tab[b.t <= cut_s])
    assert not np.array_equal(_sec(full)[~keep], _sec(b)[b.t > cut_s])     # the change is visible after it
    key = {(int(t), full.symbols[s]): i for i, (t, s) in enumerate(zip(full.t, full.sym, strict=True))}
    gone = bars.filter((pl.col("symbol") != "XLF") | (pl.col("t") <= cut))
    ended = bars.filter(pl.col("t") <= cut)
    for other in (build(gone, H, 32, sector=True), build(ended, H, 32, sector=True)):
        rows = [(j, key[(int(t), other.symbols[s])]) for j, (t, s) in enumerate(zip(other.t, other.sym, strict=True))
                if t <= cut_s]
        assert len(rows) > 500
        j, i = map(np.array, zip(*rows, strict=True))
        np.testing.assert_array_equal(_sec(other)[j], _sec(full)[i])


@pytest.mark.leakage
def test_sector_inputs_on_minute_bars_and_at_every_lookback():
    bars = synthetic(SYMS, 900, seed=6, bar_seconds=60)
    cut = bars["t"].unique().sort()[600]
    cut_s = int(cut.timestamp())
    bad = bars.with_columns([pl.when(pl.col("t") > cut).then(pl.col(c) * 1.9).otherwise(pl.col(c)).alias(c)
                             for c in COLS])
    a = build(bars, [5, 15], 32, bar_seconds=60, first_index=63, sector=True)
    b = build(bad, [5, 15], 32, bar_seconds=60, first_index=63, sector=True)
    keep = a.t <= cut_s
    assert keep.sum() > 500 and a.tab_names[-len(TAB_SECTOR):] == tuple(TAB_SECTOR)
    np.testing.assert_array_equal(a.tab[keep], b.tab[b.t <= cut_s])
    c = build(bars, [5, 15], 64, bar_seconds=60, first_index=63, sector=True)
    np.testing.assert_array_equal(a.t, c.t)
    np.testing.assert_array_equal(a.tab, c.tab)


def test_it_is_switched_off_in_the_real_configs_and_a_job_runs_with_it_on(tmp_path):
    """New inputs change what the models and the LightGBM baseline read, so switching this on goes with
    an ``eval.version`` bump: no config has it yet. The sector ETFs it reads are in the daily universe."""
    from forecast.loop import run_job as rj
    from forecast.models import gbdt

    for name in ("loop", "loop_minute"):
        real = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
        assert not (real.get("features") or {}).get("sector")
    cfg = yaml.safe_load((ROOT / "configs" / "loop.yaml").read_text(encoding="utf-8"))
    assert set(SECTOR_ETFS) <= set(cfg["data"]["symbols"])
    cfg["data"] = {"source": "synthetic", "symbols": SYMS, "n_bars": 700, "seed": 7}
    cfg["task"]["max_lookback"] = 64
    cfg["train"].update(max_epochs=1, batch_size=256)
    cfg["tiers"]["nano"].update(min_vram_gb=0)
    cfg["tiers"]["nano"]["model"].update(lookback=32, d_model=8, n_blocks=1, kernel=5, patch=4, stride=2)
    cfg["baselines"] = {}
    off, folds, dhash = rj.prepare(cfg, 32)
    cfg["features"] = {**(cfg.get("features") or {}), "sector": True}
    on, folds_on, _ = rj.prepare(cfg, 32)
    assert on.tab_names == (*off.tab_names, *TAB_SECTOR)
    np.testing.assert_array_equal(off.tab, on.tab[:, :off.tab.shape[1]])
    Q = cfg["task"]["quantiles"]
    assert gbdt.cache_key(dhash, off, folds, Q) != gbdt.cache_key(dhash, on, folds_on, Q)
    assert gbdt.features(on.X, on.tab).shape[1] == on.tab.shape[1] + len(gbdt.WINDOW_FEATURES)
    res = rj.run_job({"id": "sec1", "tier": "nano"}, cfg, tmp_path, "cpu")
    assert res["status"] == "ok", res.get("error")
    assert res["tab"] == list(on.tab_names)
    assert rj.load_model(tmp_path / "artifacts" / "sec1" / "fold0.pt").cfg["n_tab"] == on.tab.shape[1]
