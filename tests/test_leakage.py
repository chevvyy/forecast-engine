"""Look-ahead guards. These must never be skipped or weakened (CLAUDE.md)."""
import numpy as np
import polars as pl
import pytest

from forecast.data.sources import synthetic
from forecast.evaluation.splits import holdout_start, walk_forward
from forecast.features.build import build

H = [1, 5, 20]


@pytest.mark.leakage
def test_features_do_not_see_the_future():
    bars = synthetic(["SPY", "AAA", "BBB"], 400, seed=1)
    cut = bars["t"].unique().sort()[250]
    # Corrupt every bar strictly after `cut`.
    bad = bars.with_columns([
        pl.when(pl.col("t") > cut).then(pl.col(c) * 3.7).otherwise(pl.col(c)).alias(c)
        for c in ["open", "high", "low", "close", "volume"]
    ])
    a, b = build(bars, H, 32), build(bad, H, 32)
    cut_s = int(cut.timestamp())
    keep = a.t <= cut_s
    assert keep.sum() > 100
    np.testing.assert_array_equal(a.X[keep], b.X[b.t <= cut_s])
    np.testing.assert_array_equal(a.tab[keep], b.tab[b.t <= cut_s])
    np.testing.assert_array_equal(a.scale[keep], b.scale[b.t <= cut_s])
    # ...and labels that end at or before the cut are untouched too.
    done = a.t_end <= cut_s
    np.testing.assert_array_equal(a.y[done], b.y[b.t_end <= cut_s])


@pytest.mark.leakage
def test_folds_are_purged_and_holdout_is_unreachable():
    bars = synthetic(["SPY", "AAA", "BBB", "CCC"], 900, seed=2)
    ut = np.unique(bars["t"].dt.epoch("s").to_numpy())
    hs = holdout_start(ut, 0.1)
    ds = build(bars, H, 32, max_t_end=hs, first_index=63)
    assert ds.t_end.max() < hs
    folds = walk_forward(ds.t, ds.t_end, n_folds=3, val_frac=0.08, embargo_bars=5, es_frac=0.1)
    assert len(folds) == 3
    for f in folds:
        vs = ds.t[f.val].min()
        assert ds.t_end[f.train].max() < ds.t[f.es].min()      # train core purged from early-stop slice
        assert ds.t_end[f.es].max() < vs                        # nothing fitted overlaps validation labels
        assert len(np.intersect1d(f.train, f.val)) == 0 and len(np.intersect1d(f.es, f.val)) == 0
        gap_bars = np.sum((ut > ds.t_end[f.es].max()) & (ut < vs))
        assert gap_bars >= 4                                    # embargo


@pytest.mark.leakage
def test_folds_identical_across_lookbacks():
    bars = synthetic(["SPY", "AAA"], 700, seed=3)
    a = build(bars, H, 32, first_index=127)
    b = build(bars, H, 128, first_index=127)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.X, b.X[..., -32:])


@pytest.mark.leakage
def test_volatility_scaled_return_baseline_uses_training_labels_and_the_rows_own_inputs_only():
    """A baseline is fitted on a fold's training rows and then asked about validation rows. Its return
    quantiles for a row may depend on that row's own trailing inputs (``tab``) and nothing else from
    the validation block: not its labels, and not any other validation row."""
    from forecast.models.baselines import HarScaledReturn, HarTodScaledReturn

    ds = build(synthetic(["SPY", "AAA", "BBB"], 700, seed=5), H, 32)
    f = walk_forward(ds.t, ds.t_end, n_folds=3, val_frac=0.08, embargo_bars=5, es_frac=0.1)[-1]
    fit_idx = np.concatenate([f.train, f.es])
    assert ds.t_end[fit_idx].max() < ds.t[f.val].min()
    q = [0.1, 0.5, 0.9]
    tab_v = ds.tab[f.val].copy()
    tod = np.linspace(0, 1, len(ds.tab), dtype=np.float32)[:, None]     # a stand-in clock column
    for model, tab in ((HarScaledReturn(q), ds.tab), (HarTodScaledReturn(q, tod_col=2), np.hstack([ds.tab, tod]))):
        model.fit({"tab": tab[fit_idx], "y": ds.y[fit_idx]})
        tab_v = tab[f.val].copy()
        base = model.predict(None, tab_v)
        other = tab_v.copy()
        other[1:, :2] = other[1:, :2] * 3.7 + 1.0                       # every other validation row changes
        np.testing.assert_array_equal(model.predict(None, other)[0], base[0])
        assert not np.array_equal(model.predict(None, other)[1:, :, 0], base[1:, :, 0])
        # ``predict`` takes no labels at all, and ``fit`` was given none from the validation block.
        refit = type(model)(q, 2) if isinstance(model, HarTodScaledReturn) else type(model)(q)
        y_bad = ds.y.copy()
        y_bad[f.val] = 99.0
        refit.fit({"tab": tab[fit_idx], "y": y_bad[fit_idx]})
        np.testing.assert_array_equal(refit.predict(None, tab_v), base)
