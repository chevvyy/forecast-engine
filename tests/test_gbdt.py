"""LightGBM quantile baseline on tabular features (models/gbdt.py): one of the baselines every score is
measured against since eval.version 3 / minute-3 (a side reading before).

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
from forecast.features.build import TAB_XS, build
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

    # The fit is faked, so this test must run (not fail) on a machine without lightgbm too.
    real_find = importlib.util.find_spec
    monkeypatch.setattr(gbdt.importlib.util, "find_spec", lambda name, *a: object() if name == "lightgbm" else real_find(name, *a))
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


def test_without_the_baseline_a_job_stops_before_training_and_has_no_score(tmp_path, monkeypatch):
    """The baseline is part of the score: a run that cannot have it must not come out ``ok`` with a
    score against the easier baselines only, and must not spend its training budget first."""
    cfg = _cfg()
    job = {"id": "j0", "tier": "nano", "seed": 5}
    monkeypatch.setattr(rj, "fit", lambda *a, **k: pytest.fail("trained although the baseline was missing"))
    # No lightgbm on the machine: nothing is started, the job fails and says why.
    real_find = importlib.util.find_spec
    monkeypatch.setattr(gbdt.importlib.util, "find_spec", lambda name, *a: None if name == "lightgbm" else real_find(name, *a))
    monkeypatch.setattr(gbdt, "_run_child", lambda *a: pytest.fail("started without the package"))
    bare = rj.run_job({**job, "id": "j1"}, cfg, tmp_path, "cpu")
    assert bare["status"] == "error" and "score" not in bare and "fits_tier" not in bare
    assert "baselines.gbdt" in bare["error"] and "not installed" in bare["error"]
    monkeypatch.setattr(gbdt.importlib.util, "find_spec", lambda name, *a: object() if name == "lightgbm" else real_find(name, *a))
    # The child dies (a crash in native code looks like this): said in the error, remembered, not retried.
    died = []
    monkeypatch.setattr(gbdt, "_run_child", lambda *a: died.append(1) or "child exited -11: segfault")
    for rid in ("j2", "j3"):
        res = rj.run_job({**job, "id": rid}, cfg, tmp_path, "cpu")
        assert res["status"] == "error" and "child exited -11" in res["error"] and "score" not in res
    assert len(died) == 1 and len(list((tmp_path / "data" / "baselines").glob("*.failed"))) == 1
    # Windows shorter than the features need: the same, no fit.
    short = _cfg()
    short["task"]["max_lookback"] = 16
    short["tiers"]["nano"]["model"].update(lookback=16)
    res = rj.run_job({**job, "id": "j4"}, short, tmp_path, "cpu")
    assert res["status"] == "error" and "need" in res["error"]
    # A real child that cannot do its work reports instead of raising.
    assert "child exited" in gbdt._run_child(tmp_path / "nothing.npz", tmp_path / "out.npz", 3, 60)
    # Losses that do not cover the validation rows (a cache from other folds) are refused too.
    ds, folds, _ = rj.prepare(cfg, 32)
    full = [np.zeros((len(f.val), 3, 2), np.float32) for f in folds]
    rj._need_gbdt(full, {}, ds, folds)
    for bad in (full[:-1], [a[1:] for a in full], [np.full_like(a, np.nan) for a in full], None):
        with pytest.raises(RuntimeError, match="part of the score"):
            rj._need_gbdt(bad, {"error": "x"}, ds, folds)


def test_each_target_is_scored_against_the_best_baseline_with_lightgbm_among_them(tmp_path, monkeypatch):
    """With stand-in LightGBM losses (no package needed): where they are lower than every other
    baseline's the score is measured against them, where they are higher they change nothing, and the
    model's own forecasts and losses are the same either way."""
    cfg = _cfg()
    job = {"id": "p", "tier": "nano", "seed": 5}
    plain = rj.run_job(dict(job), {**cfg, "baselines": {}}, tmp_path, "cpu")
    assert plain["status"] == "ok" and "gbdt" not in plain
    pp = plain["pinball"]
    # Without LightGBM: returns against the better of unconditional and volatility-scaled quantiles.
    assert plain["ret_baseline"] in ("unconditional", "har_scaled") and plain["vol_baseline"] in ("unconditional", "har")
    assert pp["ret_baseline"] == min(pp["ret_unconditional"], pp["ret_har_scaled"])
    assert "ret_gbdt" not in pp and "vol_gbdt" not in pp

    def fake(level_ret, level_vol):
        def losses(ds, folds, quantiles, dhash, repo):
            out = [np.stack([np.full((len(f.val), 3), level_ret), np.full((len(f.val), 3), level_vol)], -1).astype(np.float32)
                   for f in folds]
            return out, {"version": gbdt.VERSION, "cached": True, "key": "k"}
        return losses

    lo_r, lo_v = 0.5 * pp["ret_baseline"], 0.5 * pp["vol_baseline"]
    monkeypatch.setattr(gbdt, "baseline_losses", fake(lo_r, lo_v))
    hard = rj.run_job({**job, "id": "h"}, cfg, tmp_path, "cpu")
    assert hard["status"] == "ok", hard.get("error")
    hp = hard["pinball"]
    assert (hard["ret_baseline"], hard["vol_baseline"]) == ("gbdt", "gbdt")
    assert abs(hp["ret_baseline"] - lo_r) < 1e-4 and abs(hp["vol_baseline"] - lo_v) < 1e-4   # float32 stand-ins
    assert (hp["ret_gbdt"], hp["vol_gbdt"]) == (hp["ret_baseline"], hp["vol_baseline"])
    assert (hp["ret_model"], hp["vol_model"]) == (pp["ret_model"], pp["vol_model"])   # the model is untouched
    assert abs(hard["skill_ret"] - (1 - hp["ret_model"] / hp["ret_gbdt"])) < 1e-6
    assert abs(hard["skill_vol"] - (1 - hp["vol_model"] / hp["vol_gbdt"])) < 1e-6
    assert abs(hard["score"] - 0.5 * (hard["skill_ret"] + hard["skill_vol"])) < 1e-6
    assert hard["score"] < plain["score"]                 # a harder baseline can only lower the score
    assert hard["dm"] != plain["dm"]                      # the DM tests are against the baseline that won
    assert hard["ret_fair"] == plain["ret_fair"]          # the reading without LightGBM is kept as it was
    # ``over_baseline`` still says how far LightGBM is ahead of what version 2 scored against.
    assert abs(hard["gbdt"]["over_baseline"]["ret"] - (1 - hp["ret_gbdt"] / pp["ret_unconditional"])) < 1e-4
    assert abs(hard["gbdt"]["over_baseline"]["vol"] - (1 - hp["vol_gbdt"] / pp["vol_baseline"])) < 1e-4
    # One target each way: LightGBM better on volatility only.
    monkeypatch.setattr(gbdt, "baseline_losses", fake(2 * pp["ret_baseline"], lo_v))
    mixed = rj.run_job({**job, "id": "m"}, cfg, tmp_path, "cpu")
    assert (mixed["ret_baseline"], mixed["vol_baseline"]) == (plain["ret_baseline"], "gbdt")
    assert mixed["skill_ret"] == plain["skill_ret"] and mixed["dm"]["ret"] == plain["dm"]["ret"]
    assert mixed["skill_vol"] == hard["skill_vol"]
    # A LightGBM worse than the others on both targets changes no number.
    monkeypatch.setattr(gbdt, "baseline_losses", fake(2 * pp["ret_baseline"], 2 * pp["vol_baseline"]))
    easy = rj.run_job({**job, "id": "e"}, cfg, tmp_path, "cpu")
    for key in ("score", "skill_ret", "skill_vol", "dm", "ret_baseline", "vol_baseline", "rank_ic_h1", "coverage_80"):
        assert easy[key] == plain[key], key
    json.dumps(hard)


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
def test_a_job_is_scored_against_the_fitted_baseline_and_later_jobs_reuse_it(tmp_path):
    cfg = _cfg()
    cfg["features"] = {"cross_section": True}     # switched on here whatever the track's config says
    job = {"id": "a", "tier": "nano", "seed": 5}
    plain = rj.run_job(dict(job), {**cfg, "baselines": {}}, tmp_path, "cpu")
    first = rj.run_job({**job, "id": "b"}, cfg, tmp_path, "cpu")
    second = rj.run_job({**job, "id": "c", "model": {"lookback": 64}}, cfg, tmp_path, "cpu")
    assert first["status"] == "ok" and second["status"] == "ok", (first.get("error"), second.get("error"))
    # The baseline is fitted next to the model, never with it: the model's losses do not move.
    for key in ("ret_fair", "rank_ic_h1", "coverage_80", "folds"):
        if key == "folds":
            strip = lambda fs: [{k: v for k, v in f.items() if "seconds" not in k} for f in fs]  # noqa: E731
            assert strip(first[key]) == strip(plain[key])
        else:
            assert first[key] == plain[key], key
    p, pp = first["pinball"], plain["pinball"]
    assert (p["ret_model"], p["vol_model"]) == (pp["ret_model"], pp["vol_model"])
    g, g2 = first["gbdt"], second["gbdt"]
    assert "error" not in g and g["cached"] is False and g2["cached"] is True and g2["key"] == g["key"]
    assert (g2["ret"], g2["vol"]) == (g["ret"], g["vol"])        # one baseline for every job of the track
    assert abs(p["ret_gbdt"] - g["ret"]) < 1e-6 and abs(p["vol_gbdt"] - g["vol"]) < 1e-6
    # Scored against the best candidate per target, LightGBM among them, and the result says which.
    rets = {k.removeprefix("ret_"): v for k, v in p.items() if k.startswith("ret_") and k not in ("ret_model", "ret_baseline")}
    vols = {k.removeprefix("vol_"): v for k, v in p.items() if k.startswith("vol_") and k not in ("vol_model", "vol_baseline")}
    assert set(rets) == {"unconditional", "har_scaled", "gbdt"} and set(vols) == {"unconditional", "har", "gbdt"}
    assert p["ret_baseline"] == min(rets.values()) == rets[first["ret_baseline"]]
    assert p["vol_baseline"] == min(vols.values()) == vols[first["vol_baseline"]]
    assert abs(first["skill_ret"] - (1 - p["ret_model"] / p["ret_baseline"])) < 1e-6
    assert abs(first["skill_vol"] - (1 - p["vol_model"] / p["vol_baseline"])) < 1e-6
    assert abs(first["score"] - 0.5 * (first["skill_ret"] + first["skill_vol"])) < 1e-6
    assert first["score"] <= plain["score"] + 1e-9
    assert abs(g["skill_ret"] - (1 - p["ret_model"] / g["ret"])) < 1e-6
    assert abs(g["skill_vol"] - (1 - p["vol_model"] / g["vol"])) < 1e-6
    assert abs(g["over_baseline"]["ret"] - (1 - g["ret"] / pp["ret_unconditional"])) < 1e-6
    assert abs(g["over_baseline"]["vol"] - (1 - g["vol"] / pp["vol_baseline"])) < 1e-6
    assert len(g["dm_ret"]) == 2 and len(g["dm_vol"]) == 2
    # Same information for both sides: LightGBM is given every side input the network gets, the
    # cross-sectional ones (eval.version 4) included.
    assert first["tab"][2:] == TAB_XS and g["features"] == len(first["tab"]) + len(gbdt.WINDOW_FEATURES)
    assert len(g["rows"]) == cfg["eval"]["n_folds"] and g["lightgbm"]
    json.dumps(first)                                            # the worker writes results as JSON
