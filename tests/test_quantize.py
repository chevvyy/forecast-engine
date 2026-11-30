"""int8 measurement jobs (``quantize:`` in a job file): they score, they never train and never compete."""
import random
import time

import numpy as np
import pytest
import yaml
from test_loop import _setup

from forecast.loop import run_job as rj
from forecast.loop.leaderboard import champions, load_results, render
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
        assert z["method"] == method and z["parent"] == parent["id"]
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
