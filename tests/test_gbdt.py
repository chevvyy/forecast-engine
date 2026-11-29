"""LightGBM quantile baseline on tabular features (models/gbdt.py): a side reading in every result.

The leakage tests and the failure-path tests need no LightGBM; the tests that fit one skip without it
(install it for the planner's test run: it is a declared dependency of the project)."""
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from forecast.data.sources import synthetic
from forecast.evaluation.metrics import pinball_rows
from forecast.features.build import build
from forecast.loop import run_job as rj
from forecast.models import gbdt
from forecast.models.baselines import HarRV

ROOT = Path(__file__).resolve().parents[1]
Q = [0.1, 0.25, 0.5, 0.75, 0.9]
H = [1, 5, 20]
needs_lightgbm = pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")


def _cfg(n_bars: int = 700) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "loop.yaml").read_text(encoding="utf-8"))
    cfg["data"] = {"source": "synthetic", "symbols": ["SPY", "AAA", "BBB", "CCC"], "n_bars": n_bars, "seed": 7}
    cfg["task"]["max_lookback"] = 64
    cfg["train"].update(max_epochs=1, batch_size=256)
    cfg["tiers"]["nano"].update(min_vram_gb=0)
    cfg["tiers"]["nano"]["model"].update(lookback=32, d_model=8, n_blocks=1, kernel=5, patch=4, stride=2)
    return cfg


def test_the_real_configs_switch_the_baseline_on_and_declare_the_package():
    for name in ("loop", "loop_minute"):
        cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
        assert cfg["baselines"]["gbdt"] is True
        # The features read the last WINDOW bars of a window, so no job may have a shorter lookback.
        lookbacks = [t["model"]["lookback"] for t in cfg["tiers"].values()]
        grid = cfg["search"]["lookback"]
        lookbacks += [v for vs in (grid.values() if isinstance(grid, dict) else [grid]) for v in vs]
        assert min(lookbacks) >= gbdt.WINDOW
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert any(d.split(">")[0].split("=")[0].strip() == "lightgbm" for d in deps)


@pytest.mark.leakage
def test_tabular_features_do_not_see_the_future_and_do_not_depend_on_the_lookback():
    bars = synthetic(["SPY", "AAA", "BBB"], 400, seed=1)
    cut = bars["t"].unique().sort()[250]
    bad = bars.with_columns([
        pl.when(pl.col("t") > cut).then(pl.col(c) * 3.7).otherwise(pl.col(c)).alias(c)
        for c in ["open", "high", "low", "close", "volume"]
    ])
    a, b = build(bars, H, 32, first_index=127), build(bad, H, 32, first_index=127)
    cut_s = int(cut.timestamp())
    keep = a.t <= cut_s
    assert keep.sum() > 100
    fa, fb = gbdt.features(a.X, a.tab), gbdt.features(b.X, b.tab)
    assert fa.shape == (len(a.t), a.tab.shape[1] + len(gbdt.WINDOW_FEATURES)) and np.isfinite(fa).all()
    np.testing.assert_array_equal(fa[keep], fb[b.t <= cut_s])
    assert not np.array_equal(fa[~keep], fb[b.t > cut_s])          # the corruption is visible after the cut
    # Same rows at another lookback, lazy windows or a plain array, whole or in chunks: same features.
    c = build(bars, H, 128, first_index=127)
    np.testing.assert_array_equal(fa, gbdt.features(c.X, c.tab))
    np.testing.assert_array_equal(fa, gbdt.features(np.asarray(a.X), a.tab, chunk=97))
    with pytest.raises(ValueError):
        gbdt.features(np.asarray(a.X)[..., -(gbdt.WINDOW - 1):], a.tab)


@pytest.mark.leakage
def test_the_baseline_is_fitted_on_training_rows_only_and_cached(tmp_path, monkeypatch):
    """What is handed to the fit: features and labels of the training block and its early-stopping
    slice, and for the validation block features only. Then one fit per track and machine."""
    cfg = _cfg()
    ds, folds, dhash = rj.prepare(cfg, 32)
    calls = []

    def fake_child(src, dst, n_folds, timeout):
        with np.load(src) as z:
            calls.append({k: z[k] for k in z.files})
        got = calls[-1]
        info = {"version": gbdt.VERSION, "lightgbm": "fake", "rounds_mean": 1.0, "rows": [], "features": 0}
        np.savez(dst, info=json.dumps(info),
                 **{f"p{k}": np.zeros((len(got[f"Fva{k}"]), len(H), 2, len(Q)), np.float32) for k in range(n_folds)})
        return None

    monkeypatch.setattr(gbdt, "_run_child", fake_child)
    monkeypatch.setattr(gbdt, "MAX_ROWS", 500)                     # the folds here have more: subsampled
    state = np.random.get_state()[1].copy()
    losses, info = gbdt.baseline_losses(ds, folds, Q, dhash, tmp_path)
    np.testing.assert_array_equal(state, np.random.get_state()[1])  # the job's random stream is untouched
    assert info["cached"] is False and "error" not in info
    sent = calls[0]
    assert sorted(sent) == sorted(["q"] + [f"{n}{k}" for k in range(len(folds))
                                           for n in ("Ftr", "Fes", "Fva", "ytr", "yes")])
    F = gbdt.features(ds.X, ds.tab)
    for k, f in enumerate(folds):
        assert len(f.train) > 500 and len(sent[f"Ftr{k}"]) == 500
        tr = f.train[gbdt._subsample(len(f.train), 500)]
        assert set(tr) <= set(f.train) and not set(tr) & set(f.val)
        np.testing.assert_array_equal(sent[f"Ftr{k}"], F[tr])
        np.testing.assert_array_equal(sent[f"ytr{k}"], ds.y[tr])
        np.testing.assert_array_equal(sent[f"Fes{k}"], F[f.es])
        np.testing.assert_array_equal(sent[f"yes{k}"], ds.y[f.es])
        np.testing.assert_array_equal(sent[f"Fva{k}"], F[f.val])
        # Every label that reaches the fit ends before the first validation row.
        assert max(ds.t_end[tr].max(), ds.t_end[f.es].max()) < ds.t[f.val].min()
        np.testing.assert_allclose(losses[k], pinball_rows(ds.y[f.val], np.zeros((len(f.val), 3, 2, 5), np.float32), Q))
    # Second call: from the cache, no fit. Another lookback has the same rows, so the same cache entry.
    monkeypatch.setattr(gbdt, "_run_child", lambda *a: pytest.fail("fitted twice"))
    ds2, folds2, _ = rj.prepare(cfg, 64)
    again, info2 = gbdt.baseline_losses(ds2, folds2, Q, dhash, tmp_path)
    assert info2["cached"] is True and info2["key"] == info["key"]
    for x, y in zip(losses, again, strict=True):
        np.testing.assert_array_equal(x, y)
    # Other bars: another entry.
    assert gbdt.cache_key("other", ds, folds, Q) != info["key"]


def test_a_missing_package_or_a_failed_fit_costs_the_reading_and_not_the_job(tmp_path, monkeypatch):
    cfg = _cfg()
    job = {"id": "j0", "tier": "nano", "seed": 5}
    plain = rj.run_job(dict(job), {**cfg, "baselines": {}}, tmp_path, "cpu")
    assert plain["status"] == "ok" and "gbdt" not in plain
    # No lightgbm on the machine: nothing is started, the job says so, every number is the same.
    real_find = importlib.util.find_spec
    monkeypatch.setattr(gbdt.importlib.util, "find_spec", lambda name, *a: None if name == "lightgbm" else real_find(name, *a))
    monkeypatch.setattr(gbdt, "_run_child", lambda *a: pytest.fail("started without the package"))
    bare = rj.run_job({**job, "id": "j1"}, cfg, tmp_path, "cpu")
    assert bare["status"] == "ok" and "not installed" in bare["gbdt"]["error"]
    for key in ("score", "skill_ret", "skill_vol", "pinball", "dm", "ret_fair", "rank_ic_h1", "coverage_80"):
        assert bare[key] == plain[key], key
    monkeypatch.setattr(gbdt.importlib.util, "find_spec", lambda name, *a: object() if name == "lightgbm" else real_find(name, *a))
    # The child dies (a crash in native code looks like this): noted, remembered, not retried.
    died = []
    monkeypatch.setattr(gbdt, "_run_child", lambda *a: died.append(1) or "child exited -11: segfault")
    for rid in ("j2", "j3"):
        res = rj.run_job({**job, "id": rid}, cfg, tmp_path, "cpu")
        assert res["status"] == "ok" and "child exited -11" in res["gbdt"]["error"]
        assert res["score"] == plain["score"]
    assert len(died) == 1 and len(list((tmp_path / "data" / "baselines").glob("*.failed"))) == 1
    # Windows shorter than the features need: an error note, no fit.
    short = _cfg()
    short["task"]["max_lookback"] = 16
    short["tiers"]["nano"]["model"].update(lookback=16)
    res = rj.run_job({**job, "id": "j4"}, short, tmp_path, "cpu")
    assert res["status"] == "ok" and "need" in res["gbdt"]["error"]
    # A real child that cannot do its work reports instead of raising.
    assert "child exited" in gbdt._run_child(tmp_path / "nothing.npz", tmp_path / "out.npz", 3, 60)


def _nonlinear(n, seed):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, 6, 32)).astype(np.float32) * 0.01
    tab = g.standard_normal((n, 2)).astype(np.float32)
    y = np.zeros((n, 3, 2), np.float32)
    y[:, :, 1] = np.abs(tab[:, :1]) + 0.1 * g.standard_normal((n, 3))      # no straight line fits this
    y[:, :, 0] = g.standard_normal((n, 3))
    return {"X": X, "tab": tab, "y": y}


@needs_lightgbm
def test_model_contract_and_it_learns_what_a_linear_baseline_cannot(tmp_path):
    tr, es, va = _nonlinear(4000, 1), _nonlinear(1000, 2), _nonlinear(1000, 3)
    m = gbdt.LgbmQuantile(Q)
    st = m.fit(tr, es)
    p = m.predict(va["X"], va["tab"])
    assert p.shape == (1000, 3, 2, 5) and p.dtype == np.float32 and (np.diff(p, axis=-1) >= 0).all()
    assert st["features"] == 2 + len(gbdt.WINDOW_FEATURES) and st["rows"] == 4000
    har = HarRV(Q)
    har.fit(tr)
    lg = pinball_rows(va["y"], p, Q).mean((0, 1))
    lh = pinball_rows(va["y"], har.predict(va["X"], va["tab"]), Q).mean((0, 1))
    assert lg[1] < 0.5 * lh[1]              # volatility: |tab| is learnable by trees, not by a line
    assert abs(lg[0] / lh[0] - 1) < 0.03    # returns are noise: no better, and not much worse
    m.save(tmp_path / "m.json")
    m2 = gbdt.LgbmQuantile([0.5])
    m2.load(tmp_path / "m.json")
    np.testing.assert_array_equal(p, m2.predict(va["X"], va["tab"]))
    # Same data, same trees: the baseline is one thing per track, not one per run.
    again = gbdt.LgbmQuantile(Q)
    again.fit(tr, es)
    np.testing.assert_array_equal(p, again.predict(va["X"], va["tab"]))
    assert m.vram_estimate({}) == 0.0


@needs_lightgbm
def test_a_job_records_the_baseline_without_changing_any_score(tmp_path):
    cfg = _cfg()
    job = {"id": "a", "tier": "nano", "seed": 5}
    plain = rj.run_job(dict(job), {**cfg, "baselines": {}}, tmp_path, "cpu")
    first = rj.run_job({**job, "id": "b"}, cfg, tmp_path, "cpu")
    second = rj.run_job({**job, "id": "c", "model": {"lookback": 64}}, cfg, tmp_path, "cpu")
    assert first["status"] == "ok" and second["status"] == "ok", (first.get("error"), second.get("error"))
    for key in ("score", "skill_ret", "skill_vol", "pinball", "dm", "ret_fair", "rank_ic_h1", "coverage_80", "folds"):
        if key == "folds":
            strip = lambda fs: [{k: v for k, v in f.items() if "seconds" not in k} for f in fs]  # noqa: E731
            assert strip(first[key]) == strip(plain[key])
        else:
            assert first[key] == plain[key], key
    g, g2 = first["gbdt"], second["gbdt"]
    assert "error" not in g and g["cached"] is False and g2["cached"] is True and g2["key"] == g["key"]
    assert (g2["ret"], g2["vol"]) == (g["ret"], g["vol"])        # one baseline for every job of the track
    p = first["pinball"]
    assert abs(g["skill_ret"] - (1 - p["ret_model"] / g["ret"])) < 1e-6
    assert abs(g["skill_vol"] - (1 - p["vol_model"] / g["vol"])) < 1e-6
    assert abs(g["over_baseline"]["ret"] - (1 - g["ret"] / p["ret_baseline"])) < 1e-6
    assert abs(g["over_baseline"]["vol"] - (1 - g["vol"] / p["vol_baseline"])) < 1e-6
    assert len(g["dm_ret"]) == 2 and len(g["dm_vol"]) == 2 and g["features"] == 2 + len(gbdt.WINDOW_FEATURES)
    assert len(g["rows"]) == cfg["eval"]["n_folds"] and g["lightgbm"]
    json.dumps(first)                                            # the worker writes results as JSON
