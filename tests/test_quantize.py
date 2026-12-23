"""int8 measurement jobs (``quantize:`` in a job file): they score, they never train and never compete."""
import json
import random
import time

import numpy as np
import pytest
import yaml
from test_loop import _setup

from forecast.loop import run_job as rj
from forecast.loop import worker as wk
from forecast.loop.leaderboard import INT8_HOLDS, champions, load_results, measurements, render
from forecast.loop.worker import Git, step
from forecast.serving import quantize as q8


def test_a_quantize_job_scores_the_int8_model_next_to_the_float_one_and_never_competes(tmp_path):
    a, _ = _setup(tmp_path)
    ga = Git(a, "loop")
    rng = random.Random(1)
    step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)
    parent = champions(load_results(a))["mid"]
    q = a / "jobs" / "queued"
    for name, method in (("z1", "static"), ("z2", "dynamic")):
        (q / f"{name}.yaml").write_text(yaml.safe_dump(
            {"id": name, "tier": "mid", "kind": "quantize", "init_from": parent["id"], "quantize": method}))
    assert ga.publish("queue", ["jobs"])
    msgs = [step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True) for _ in range(2)]
    assert all(m.endswith(" measured") for m in msgs), msgs
    res = {r["id"]: r for r in load_results(a)}
    for name, method in (("z1", "static"), ("z2", "dynamic")):
        r = res[name]
        assert r["status"] == "measured", r.get("error")
        z = r["quantize"]
        assert z["method"] == method and z["parent"] == parent["id"] and z["reduce_range"] is True
        # The float side is the parent's fold models (stored as float16) through onnxruntime on the same
        # rows: the parent's own recorded score, to rounding.
        assert abs(z["float"]["score"] - parent["score"]) < 1e-3
        assert abs(z["float"]["ret_model"] - parent["pinball"]["ret_model"]) < 1e-3
        # The result's own numbers are the int8 model's, against the same baselines as the parent.
        assert r["pinball"]["ret_baseline"] == pytest.approx(parent["pinball"]["ret_baseline"])
        assert r["pinball"]["vol_baseline"] == pytest.approx(parent["pinball"]["vol_baseline"])
        assert z["change"]["score"] == pytest.approx(r["score"] - z["float"]["score"], abs=1e-6)
        assert z["change"]["ret_loss"] == pytest.approx(r["pinball"]["ret_model"] / z["float"]["ret_model"] - 1, abs=1e-6)
        assert 0 < z["max_abs_diff"] < 1.0                       # int8 is not the float model, and not garbage
        assert r["model"] == parent["model"] and r["train"] == {}
        assert [f["n_val"] for f in r["folds"]] == [f["n_val"] for f in parent["folds"]]
        assert (a / "artifacts" / name / "model.onnx").stat().st_size == r["onnx_bytes"]
        assert rj.artifact_dir(name, a) is None                  # no checkpoints: never a parent or teacher
    assert res["z1"]["folds"][0]["calibration_rows"] > 0 and res["z2"]["folds"][0]["calibration_rows"] == 0
    # Never a champion, whatever it scored, and not a row of the board.
    best = dict(res["z1"], score=parent["score"] + 1.0)
    assert champions([*load_results(a), best])["mid"]["id"] == parent["id"]
    board = render(load_results(a))
    assert "z1" not in board and "2 int8 measurements" in board and "0 failed" in board
    # Shown under the champions as measurements of their parent, never under their own id.
    rows = measurements(load_results(a))
    assert [(m["parent"], m["method"], m["champion"]) for m in rows] == [(parent["id"], "dynamic", True), (parent["id"], "static", True)]
    for m in rows:
        z = res["z1" if m["method"] == "static" else "z2"]
        assert m["change"] == pytest.approx(z["quantize"]["change"]["score"]) and m["bytes"] == z["onnx_bytes"]
        assert m["holds"] == (m["change"] >= -0.002) and m["limit"] == -0.002
    assert "## int8 versions of finished runs" in board and board.count(f"| mid | {parent['id']} (champion) |") == 2
    # The worker goes on inventing jobs with measured results among the results.
    assert " ok " in step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)


def test_a_quantize_job_that_asks_for_training_is_refused(tmp_path):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    parent = rj.run_job({"id": "t1", "tier": "nano"}, cfg, a, "cpu")
    assert parent["status"] == "ok", parent.get("error")
    for bad in ({"quantize": "static", "init_from": "t1", "sparsity": 0.3}, {"quantize": "static", "init_from": "t1", "teacher": "t1"},
                {"quantize": "static"}, {"quantize": "int4", "init_from": "t1"}):
        res = rj.run_job({"id": "zz", "tier": "nano", **bad}, cfg, a, "cpu")
        assert res["status"] == "error" and "quantize" in res["error"], res
    before = sorted(p.name for p in (a / "artifacts" / "t1").iterdir())
    assert before == ["fold0.pt", "fold1.pt", "fold2.pt", "model.onnx"]   # the parent's files are untouched


@pytest.mark.leakage
def test_static_calibration_rows_come_from_the_training_block_only(tmp_path, monkeypatch):
    """The activation ranges of a statically quantised model are fixed from data. If validation rows
    were among them, the int8 model would have seen the inputs it is then scored on."""
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    parent = rj.run_job({"id": "t1", "tier": "nano"}, cfg, a, "cpu")
    assert parent["status"] == "ok", parent.get("error")
    ds, folds, _ = rj.prepare(cfg, parent["model"]["lookback"])
    for k, f in enumerate(folds):
        idx, batches = rj._calibration(ds, f, seed=5 + k, rows=300, batch=128)
        assert len(idx) == 300 and len(set(idx.tolist())) == 300
        assert set(idx.tolist()) <= set(f.train.tolist())
        assert not set(idx.tolist()) & (set(f.val.tolist()) | set(f.es.tolist()))
        assert ds.t_end[idx].max() < ds.t[f.val].min()            # and their label bars end before validation starts
        assert set(batches[0]) == {"x", "tab"}                    # inputs only: no label is handed over
        np.testing.assert_array_equal(np.concatenate([b["x"] for b in batches]), np.asarray(ds.X[idx]))
        np.testing.assert_array_equal(np.concatenate([b["tab"] for b in batches]), ds.tab[idx])
    # What the job hands to the quantiser is exactly that sample, for every fold.
    seen = []
    real = q8.quantize
    monkeypatch.setattr(rj.Q8, "quantize", lambda src, dst, method, calib=None: (seen.append(calib), real(src, dst, method, calib))[1])
    res = rj.run_job({"id": "z1", "tier": "nano", "init_from": "t1", "quantize": "static", "seed": 5}, cfg, a, "cpu")
    assert res["status"] == "measured", res.get("error")
    assert len(seen) == len(folds)
    for k, (f, got) in enumerate(zip(folds, seen, strict=True)):
        _, want = rj._calibration(ds, f, seed=5 + k)
        np.testing.assert_array_equal(np.concatenate([b["x"] for b in got]), np.concatenate([b["x"] for b in want]))


@pytest.mark.parametrize("method", ["static", "dynamic"])
def test_int8_weights_stay_in_the_range_that_cannot_saturate(tmp_path, method):
    """Full-range int8 weights overflow onnxruntime's 16-bit sums on CPUs without VNNI, so one file
    forecasts differently on two machines. Checked on the file, so it holds on whatever CPU runs this."""
    import onnx
    from onnx import numpy_helper

    a, _ = _setup(tmp_path)
    assert rj.run_job({"id": "t1", "tier": "nano"}, rj.load_cfg(a), a, "cpu")["status"] == "ok"
    src, dst = a / "artifacts" / "t1" / "model.onnx", tmp_path / "q.onnx"
    rng = np.random.default_rng(0)
    calib = [{"x": rng.standard_normal((64, 6, 32)).astype(np.float32), "tab": rng.standard_normal((64, 2)).astype(np.float32)}]
    q8.quantize(src, dst, method, calib)
    weights = [w for w in (numpy_helper.to_array(t) for t in onnx.load(dst).graph.initializer) if w.dtype == np.int8 and w.ndim > 1]
    assert weights
    assert max(int(np.abs(w.astype(np.int16)).max()) for w in weights) == 64


def test_scoring_stops_at_the_deadline(tmp_path):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    assert rj.run_job({"id": "t1", "tier": "nano"}, cfg, a, "cpu")["status"] == "ok"
    path = a / "artifacts" / "t1" / "model.onnx"
    x, tab = np.zeros((4, 6, 32), np.float32), np.zeros((4, 2), np.float32)
    assert q8.ort_predict(path, x, tab, batch=2).shape[0] == 4
    with pytest.raises(TimeoutError):
        q8.ort_predict(path, x, tab, batch=2, deadline=time.time() - 1)
    res = rj.run_job({"id": "z1", "tier": "nano", "init_from": "t1", "quantize": "dynamic", "max_minutes": 0}, cfg, a, "cpu")
    assert res["status"] == "error" and "TimeoutError" in res["error"]


def test_the_board_takes_only_well_formed_measurements_and_judges_them_by_the_limits_fixed_beforehand():
    """Results are worker-written data, and the limits were written down before the first real number."""
    assert INT8_HOLDS == {"nano": -0.002, "mid": -0.002, "large": -0.001}

    def run(i, tier, score, version=3):
        return {"id": i, "status": "ok", "fits_tier": True, "tier": tier, "score": score, "eval_version": version,
                "skill_ret": 0.0, "skill_vol": 2 * score, "dm": {"all": [0.0, 0.5]}, "params": 1, "onnx_bytes": 102400,
                "cpu_ms_per_forecast": 1.0, "peak_vram_gb": 0.1, "job": {"seed": 1}}

    def m8(i, tier, parent, change, size=51200, ms=2.0, method="static", version=3, finished="2026-11-30T01:00:00+00:00", **over):
        r = {"id": i, "status": "measured", "tier": tier, "eval_version": version, "score": 0.005 + change,
             "onnx_bytes": size, "cpu_ms_per_forecast": ms, "finished": finished,
             "quantize": {"parent": parent, "method": method, "change": {"score": change, "ret_loss": 0.001, "vol_loss": 0.002},
                          "float": {"score": 0.005, "onnx_bytes": 102400, "cpu_ms_per_forecast": 1.0}}}
        r.update(over)
        return r

    runs = [run("big", "large", 0.005), run("big2", "large", 0.004), run("small", "nano", 0.005), run("old", "nano", 0.9, version=2)]
    good = [m8("a", "large", "big", -0.0010), m8("b", "large", "big2", -0.0011, size=102400, ms=0.5),
            m8("c", "nano", "small", -0.0020, size=122880, ms=1.5, method="dynamic"),
            m8("c0", "nano", "small", -0.5, method="dynamic", finished="2026-11-29T01:00:00+00:00")]   # an earlier measurement: replaced
    bad = [m8("d", "large", "nobody", 0.0), m8("e", "large", "small", 0.0), m8("f", "nano", "old", 0.0),
           m8("g", "large", "big", 0.0, method="int4"), m8("h", "large", "big", float("nan")),
           m8("i", "large", "big", 0.0, quantize="static"), m8("j", "large", "big | x", 0.0),
           m8("k", "large", "big", 0.0, version=2), m8("l", "large", "big", 0.0, onnx_bytes="9"),
           m8("m", "huge", "big", 0.0), m8("n", "large", "big", True)]
    rows = measurements(runs + good + bad, 3)
    assert [(m["tier"], m["parent"], m["method"], m["holds"], m["buys"], m["champion"]) for m in rows] == [
        ("nano", "small", "dynamic", True, [], True),
        ("large", "big", "static", True, ["smaller file"], True),
        ("large", "big2", "static", False, ["faster forecast"], False)]
    board = render(runs + good + bad, 3)
    assert "| nano | small (champion) | dynamic | +0.0050 | +0.0030 | -0.0020 | +0.10% | +0.20% | yes | 100 -> 120 (+20%) | 1.000 -> 1.500 (+50%) | nothing |" in board
    assert "| large | big2 | static | +0.0050 | +0.0039 | -0.0011 | +0.10% | +0.20% | NO |" in board
    assert "nobody" not in board and "big | x" not in board
    assert "int8 versions" not in render(runs, 3)                       # no measurement, no section
    assert champions(runs + good + bad, 3)["large"]["id"] == "big"       # and they still never compete


def test_a_static_measurement_that_holds_puts_the_int8_file_beside_the_champion_and_nowhere_else(tmp_path, monkeypatch):
    """Backlog 'Phone tier' 2b: the file serving may load. Only for the tier's current champion, only
    static, only while the latest measurement holds; never a run folder of its own."""
    a, _ = _setup(tmp_path)
    ga = Git(a, "loop")
    rng = random.Random(1)
    step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)
    step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)
    runs = sorted((r for r in load_results(a) if r["status"] == "ok"), key=lambda r: r["score"])
    champ, other = runs[-1], runs[0]
    assert champ["id"] != other["id"] and (a / "models" / champ["id"] / "model.onnx").is_file()
    q = a / "jobs" / "queued"

    def measure(name, parent, method="static"):
        (q / f"{name}.yaml").write_text(yaml.safe_dump(
            {"id": name, "tier": "mid", "kind": "quantize", "init_from": parent, "quantize": method}))
        assert ga.publish("queue", ["jobs"])
        assert step("wa", ["mid"], ga, rng, repo=a, device="cpu", allow_cpu=True).endswith(" measured")
        return {r["id"]: r for r in load_results(a)}[name]

    folder = a / "models" / champ["id"]
    f, note = folder / q8.INT8_FILE, folder / q8.INT8_NOTE
    before = sorted(p.name for p in (a / "models").iterdir())
    monkeypatch.setattr(wk, "INT8_HOLDS", {"nano": -1.0, "mid": -1.0, "large": -1.0})   # tiny synthetic models: let it hold
    # Not the champion, or not static: nothing is kept.
    measure("z0", other["id"])
    measure("z1", champ["id"], "dynamic")
    assert not f.exists() and not list((a / "models").rglob("*int8*"))
    # Static, the champion, holds: the file and its note, committed and pushed with the result.
    z2 = measure("z2", champ["id"])
    assert f.read_bytes() == (a / "artifacts" / "z2" / "model.onnx").read_bytes() and f.stat().st_size == z2["onnx_bytes"]
    assert yaml.safe_load(note.read_text()) == {"measurement": "z2", "parent": champ["id"], "method": "static",
                                                "bytes": z2["onnx_bytes"], "sha256": q8.sha256(f)}
    assert ga.run("status", "--porcelain", "--", "models").stdout == ""
    assert f"models/{champ['id']}/{q8.INT8_FILE}" in ga.run("show", "--name-only", "--format=", "HEAD").stdout
    assert sorted(p.name for p in (a / "models").iterdir()) == before          # no folder of its own
    assert sorted(p.name for p in folder.iterdir()) == ["fold0.pt", "fold1.pt", "fold2.pt", "model.int8.json",
                                                        "model.int8.onnx", "model.onnx"]
    assert rj.artifact_dir("z2", a) is None and champions(load_results(a))["mid"]["id"] == champ["id"]
    results = load_results(a)
    assert q8.kept_int8(folder, champ["id"], "mid", results, champ["eval_version"], -1.0)["id"] == "z2"
    # Every link is checked by the reader: the limit, the tier, the version, the run, the bytes.
    assert q8.kept_int8(folder, champ["id"], "mid", results, champ["eval_version"], z2["quantize"]["change"]["score"] + 1e-6) is None
    assert q8.kept_int8(folder, champ["id"], "nano", results, champ["eval_version"], -1.0) is None
    assert q8.kept_int8(folder, champ["id"], "mid", results, "other", -1.0) is None
    assert q8.kept_int8(folder, other["id"], "mid", results, champ["eval_version"], -1.0) is None
    assert q8.kept_int8(folder, champ["id"], "mid", [r for r in results if r["id"] != "z2"], champ["eval_version"], -1.0) is None
    assert q8.kept_int8(folder, champ["id"], "mid", [dict(r, status="ok") if r["id"] == "z2" else r for r in results],
                        champ["eval_version"], -1.0) is None
    good = f.read_bytes()
    f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    assert q8.kept_int8(folder, champ["id"], "mid", results, champ["eval_version"], -1.0) is None
    f.write_bytes(good)
    for text in ("[]", "not json", json.dumps({"measurement": "../z2", "parent": champ["id"], "sha256": q8.sha256(f)})):
        note.write_text(text)
        assert q8.kept_int8(folder, champ["id"], "mid", results, champ["eval_version"], -1.0) is None
    # A later measurement that does not hold takes the file away again: the latest one decides.
    monkeypatch.setattr(wk, "INT8_HOLDS", {"nano": 1.0, "mid": 1.0, "large": 1.0})
    measure("z3", champ["id"])
    assert not f.exists() and not note.exists()
    assert ga.run("status", "--porcelain", "--", "models").stdout == ""
    assert sorted(p.name for p in folder.iterdir()) == ["fold0.pt", "fold1.pt", "fold2.pt", "model.onnx"]
