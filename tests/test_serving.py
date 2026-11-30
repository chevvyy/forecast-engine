"""Serving (src/forecast/serving): the inputs a forecast is made from are the training inputs, the
served numbers are the champion's, and the HTTP layer is read-only.

The HTTP tests need fastapi and httpx (the project's ``serving`` extra plus the test client's
dependency); they skip without them. Everything else runs on the core dependencies."""
import inspect
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from forecast.data.sources import synthetic
from forecast.features.build import build
from forecast.loop.run_job import load_model, run_job
from forecast.serving.forecaster import Forecaster, NoForecastError, NotServedError, latest_inputs
from forecast.utils.common import write_json

ROOT = Path(__file__).resolve().parents[1]


def _same_as_training_rows(bars: pl.DataFrame, horizons: list[int], lookback: int, first_index: int,
                           bar_seconds: int | None, n: int = 15) -> None:
    ds = build(bars, horizons, lookback, first_index=first_index, bar_seconds=bar_seconds)
    rows = np.random.default_rng(0).choice(len(ds.t), n, replace=False)
    for k in rows:
        sym = ds.symbols[ds.sym[k]]
        # Everything after the row's bar is cut away, for every symbol: the forecast at that bar may
        # only be made from what is left, and must be the row the model was trained on.
        seen = bars.filter(pl.col("t").dt.epoch("s") <= int(ds.t[k]))
        got = latest_inputs(seen, sym, lookback, first_index=first_index, bar_seconds=bar_seconds)
        assert got["t"] == ds.t[k] and got["known"] == ds.known[k]
        assert np.array_equal(got["x"], ds.X[int(k)])
        assert np.array_equal(got["tab"], ds.tab[k]) and got["tab_names"] == ds.tab_names
        assert got["scale"] == float(ds.scale[k])


@pytest.mark.leakage
def test_serving_inputs_at_a_bar_are_the_training_row_of_that_bar_daily():
    _same_as_training_rows(synthetic(["SPY", "AAA", "BBB"], 400, seed=1), [1, 5, 20], 32, 63, None)


@pytest.mark.leakage
def test_serving_inputs_at_a_bar_are_the_training_row_of_that_bar_minute():
    bars = synthetic(["SPY", "AAA", "BBB"], 3000, seed=2, bar_seconds=60)
    _same_as_training_rows(bars, [5, 15], 30, 59, 60)
    # Soon after a session open the window would cross the overnight gap: no forecast, as in training.
    t = bars.filter(pl.col("symbol") == "AAA")["t"].dt.epoch("s").to_numpy()
    opens = t[1:][np.diff(t) != 60]
    seen = bars.filter(pl.col("t").dt.epoch("s") <= int(opens[-1]) + 20 * 60)
    with pytest.raises(NoForecastError):
        latest_inputs(seen, "AAA", 30, first_index=59, bar_seconds=60)


def test_too_little_history_is_no_forecast_and_an_unknown_symbol_is_not_served():
    bars = synthetic(["SPY", "AAA"], 50, seed=3)
    with pytest.raises(NoForecastError):
        latest_inputs(bars, "AAA", 32)
    with pytest.raises(NotServedError):
        latest_inputs(bars, "ZZZ", 32)


@pytest.fixture(scope="module")
def served(tmp_path_factory) -> tuple[Path, dict, dict]:
    """A repository with one trained nano champion in ``models/``, as the loop leaves it."""
    repo = tmp_path_factory.mktemp("serving")
    cfg = yaml.safe_load((ROOT / "configs" / "loop.yaml").read_text(encoding="utf-8"))
    cfg["data"] = {"source": "synthetic", "symbols": ["SPY", "AAA", "BBB", "CCC"], "n_bars": 700, "seed": 7}
    cfg["task"]["max_lookback"] = 64
    cfg["train"].update(max_epochs=1, batch_size=256)
    cfg["tiers"]["nano"].update(min_vram_gb=0)
    cfg["tiers"]["nano"]["model"].update(lookback=32, d_model=8, n_blocks=1, kernel=5, patch=4, stride=2)
    cfg["baselines"] = {}
    (repo / "configs").mkdir()
    (repo / "configs" / "loop.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    res = run_job({"id": "champ", "tier": "nano", "kind": "train", "seed": 3}, cfg, repo=repo, device="cpu")
    assert res["status"] == "ok", res.get("error")
    shutil.copytree(repo / "artifacts" / "champ", repo / "models" / "champ")
    write_json(repo / "results" / "champ.json", res)
    # Worker-written files the server must shrug off: a better "champion" without files, and one whose
    # id points outside models/.
    write_json(repo / "results" / "ghost.json", {**res, "id": "ghost", "tier": "mid", "score": 9.0})
    write_json(repo / "results" / "evil.json", {**res, "id": "../artifacts/champ", "tier": "large", "score": 9.0})
    return repo, cfg, res


def test_forecast_is_the_champions_output_at_the_last_bar_in_real_units(served):
    repo, cfg, res = served
    fc = Forecaster(repo)
    assert set(fc.models) == {"nano"} and fc.models["nano"]["run"] == "champ"
    out = fc.forecast("aaa", "nano")
    bars = fc.bars()
    last = bars.filter(pl.col("symbol") == "AAA")["t"].max()
    assert out["as_of"] == last.isoformat() and out["symbol"] == "AAA"
    assert [h["bars"] for h in out["horizons"]] == cfg["task"]["horizons"]
    inp = latest_inputs(bars, "AAA", 32, first_index=63)
    # The exported file is the last fold's model; the checkpoint is stored in half precision.
    with torch.no_grad():
        want = load_model(repo / "models" / "champ" / "fold2.pt").eval()(
            torch.from_numpy(inp["x"][None]), torch.from_numpy(inp["tab"][None]))[0].numpy()
    for hi, h in enumerate(out["horizons"]):
        sc = inp["scale"] * np.sqrt(h["bars"])
        assert np.allclose(h["return"], want[hi, 0] * sc, rtol=0.01, atol=0.005 * sc)
        assert np.allclose(h["volatility"], np.exp(want[hi, 1]) * sc, rtol=0.01)
        assert np.all(np.diff(h["return"]) >= 0) and np.all(np.diff(h["volatility"]) >= 0)
        assert min(h["volatility"]) > 0
    v = out["model"]["validation"]
    assert v["score"] == pytest.approx(res["score"]) and v["skill_volatility"] == pytest.approx(res["skill_vol"])
    assert v["runs_selected_from"] == 3 and len(v["dm_p"]) == 3 and v["coverage_80"]
    assert "advice" in out["disclaimer"]
    with pytest.raises(NotServedError):
        fc.forecast("AAA", "mid")      # its best result has no committed files
    with pytest.raises(NotServedError):
        fc.forecast("AAA", "large")    # its best result names a path, not a run
    with pytest.raises(NotServedError):
        fc.forecast("NOPE", "nano")
    with pytest.raises(NotServedError):
        fc.forecast("../x", "nano")


def test_int8_is_served_only_when_asked_and_quotes_its_own_measurement(served, tmp_path, monkeypatch):
    """Backlog 'Phone tier' 2b. Asked for, the champion's committed int8 file answers and the validation
    numbers are the int8 measurement's; not asked for, nothing changes; a file that is not the measured
    one is not loaded."""
    from forecast.loop import worker as wk
    from forecast.serving import forecaster as fmod
    from forecast.serving.quantize import INT8_FILE, INT8_NOTE

    src, cfg, res = served
    repo = tmp_path / "repo"
    shutil.copytree(src, repo)
    float_before = Forecaster(repo).forecast("AAA", "nano")
    job = {"id": "q8", "tier": "nano", "kind": "quantize", "init_from": "champ", "quantize": "static", "seed": 3}
    m = run_job(job, cfg, repo=repo, device="cpu")
    assert m["status"] == "measured", m.get("error")
    write_json(repo / "results" / "q8.json", m)
    loose = {"nano": -1.0, "mid": -1.0, "large": -1.0}     # a tiny synthetic model: let the measurement hold
    monkeypatch.setattr(wk, "INT8_HOLDS", loose)
    assert wk.keep_int8(job, m, {"nano": res}, repo)
    folder = repo / "models" / "champ"
    # Not asked for: the float model, and a response of exactly the shape and numbers it had before.
    assert Forecaster(repo).forecast("AAA", "nano") == float_before
    assert set(float_before["model"]) == {"run", "lookback", "params", "finished", "validation"}
    # Asked for, but the measurement does not hold by the real limits or the limits are met: decided by INT8_HOLDS.
    monkeypatch.setattr(fmod, "INT8_HOLDS", {"nano": 1.0, "mid": 1.0, "large": 1.0})
    assert Forecaster(repo, int8=True).models["nano"]["precision"] == "float32"
    monkeypatch.setattr(fmod, "INT8_HOLDS", loose)
    fc = Forecaster(repo, int8=True)
    out = fc.forecast("AAA", "nano")
    mod = out["model"]
    assert mod["run"] == "champ" and mod["precision"] == "int8" and fc.describe()["models"]["nano"]["precision"] == "int8"
    v, z = mod["validation"], m["quantize"]
    assert v["score"] == pytest.approx(m["score"]) and v["skill_volatility"] == pytest.approx(m["skill_vol"])
    assert v["score"] != pytest.approx(res["score"], abs=1e-9) and "seed_mean" not in v
    assert v["dm_p"]["vol"] == pytest.approx(m["dm"]["vol"][1]) and v["runs_selected_from"] == 3
    assert mod["int8"]["measurement"] == "q8" and mod["int8"]["float_score"] == pytest.approx(z["float"]["score"])
    assert mod["int8"]["change_score"] == pytest.approx(z["change"]["score"]) and mod["int8"]["limit"] == -1.0
    assert mod["int8"]["file_bytes"] == (folder / INT8_FILE).stat().st_size
    # The int8 model's own numbers: near the float forecast, and not the float forecast.
    for a, b in zip(out["horizons"], float_before["horizons"], strict=True):
        sc = max(b["volatility"])
        assert np.allclose(a["return"], b["return"], atol=0.5 * sc) and np.allclose(a["volatility"], b["volatility"], rtol=0.5)
    assert out["horizons"] != float_before["horizons"]
    assert {k: out[k] for k in out if k not in ("horizons", "model")} == {
        k: float_before[k] for k in float_before if k not in ("horizons", "model")}
    # A file that is not byte for byte the measured one, or has no note, is not loaded: float, and it says so.
    good = (folder / INT8_FILE).read_bytes()
    (folder / INT8_FILE).write_bytes(good + b"\0")
    tampered = Forecaster(repo, int8=True)
    assert tampered.models["nano"]["precision"] == "float32" and tampered.models["nano"]["int8"] is None
    assert tampered.forecast("AAA", "nano")["horizons"] == float_before["horizons"]
    (folder / INT8_FILE).write_bytes(good)
    (folder / INT8_NOTE).unlink()
    assert Forecaster(repo, int8=True).models["nano"]["precision"] == "float32"


def test_a_forecast_can_only_be_asked_for_the_last_bar():
    """No date parameter: a forecast whose label bars exist could be scored against the final holdout."""
    assert list(inspect.signature(Forecaster.forecast).parameters) == ["self", "symbol", "tier"]


def test_a_track_with_inputs_serving_does_not_build_is_refused(served):
    repo, cfg, _ = served
    with pytest.raises(NotImplementedError):
        Forecaster(repo, cfg={**cfg, "features": {"cross_section": True}})


def test_serving_needs_no_torch():
    code = "import sys; import forecast.serving.forecaster; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(ROOT / "src")}).returncode == 0


def test_the_http_layer_is_read_only_and_maps_errors(served):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from forecast.serving.api import create_app

    repo, _, res = served
    client = TestClient(create_app(Forecaster(repo)))
    assert client.get("/health").json() == {"status": "ok", "track": "loop", "eval_version": res["eval_version"],
                                            "tiers": ["nano"]}
    assert client.get("/models").json()["models"]["nano"]["run"] == "champ"
    ok = client.get("/forecast/AAA")
    assert ok.status_code == 200 and len(ok.json()["horizons"]) == 3
    assert client.get("/forecast/NOPE").status_code == 404
    assert client.get("/forecast/AAA", params={"tier": "mid"}).status_code == 404
    assert client.get("/forecast/AAA", params={"tier": "xl"}).status_code == 422
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)("/forecast/AAA").status_code == 405


def test_the_serving_extra_declares_what_the_http_layer_imports():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    names = {d.split(">")[0].split("=")[0].strip() for d in extras["serving"]}
    assert {"fastapi", "uvicorn"} <= names
