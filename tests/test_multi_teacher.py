"""Distil jobs with several teachers (``teacher: [run ids]``, ADR-0012): the student learns from the
mean of the teachers' fold-k forecasts on fold k's training rows. An ordinary run otherwise."""
import json

import numpy as np
import pytest
from test_ensemble import _seeds
from test_loop import _setup

from forecast.loop import run_job as rj
from forecast.loop import worker as W
from forecast.loop.leaderboard import _made_by, config_key
from forecast.training.trainer import predict


def test_a_student_of_several_teachers_learns_from_the_mean_of_their_fold_forecasts(tmp_path, monkeypatch):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    runs = _seeds(a, cfg)
    ids = [r["id"] for r in runs]
    seen, real_fit = [], rj.fit

    def fit(model, tr, es, tcfg, Q, device, teacher_pred=None, **kw):
        seen.append(teacher_pred)
        return real_fit(model, tr, es, tcfg, Q, device, teacher_pred=teacher_pred, **kw)

    monkeypatch.setattr(rj, "fit", fit)
    res = rj.run_job({"id": "m1", "tier": "nano", "kind": "distill", "teacher": ids, "seed": 5}, cfg, a, "cpu")
    assert res["status"] == "ok", res.get("error")
    ds, folds, dhash = rj.prepare(cfg, res["model"]["lookback"])
    assert len(seen) == len(folds) and res["data_hash"] == dhash
    for k, f in enumerate(folds):
        X, tab = ds.X.subset(f.train), ds.tab[f.train]
        each = [predict(rj.load_model(a / "artifacts" / i / f"fold{k}.pt"), X, tab, "cpu") for i in ids]
        # fold k's target is the mean of the teachers' fold-k models on fold k's TRAINING rows: one row
        # per training row, so no validation row of the fold is among them
        assert seen[k].shape[0] == len(f.train) and seen[k].dtype == np.float32
        np.testing.assert_allclose(seen[k], np.mean(each, axis=0), rtol=0, atol=1e-6)
        assert not np.allclose(seen[k], each[0], atol=1e-6)
    # An ordinary run: checkpoints, a score, one model's size; the job in the result names the teachers.
    assert rj.artifact_dir("m1", a) is not None and res["params"] == runs[0]["params"]
    assert res["job"]["teacher"] == ids and "ensemble" not in res
    assert _made_by(res) == "distilled from the mean of 3 teachers (s0, s1, s2)"
    one = rj.run_job({"id": "m2", "tier": "nano", "kind": "distill", "teacher": "s0", "seed": 5}, cfg, a, "cpu")
    assert one["status"] == "ok" and config_key(one) != config_key(res)
    assert one["pinball"]["ret_model"] != res["pinball"]["ret_model"]
    # The same job again gives the same numbers, and a prune job takes several teachers too.
    again = rj.run_job({"id": "m3", "tier": "nano", "kind": "distill", "teacher": ids, "seed": 5}, cfg, a, "cpu")
    assert again["pinball"] == res["pinball"] and config_key(again) == config_key(res)
    (a / "results" / "m1.json").write_text(json.dumps(res))
    pr = rj.run_job({"id": "m4", "tier": "nano", "kind": "prune", "init_from": "m1", "sparsity": 0.5,
                     "teacher": ids[:2]}, cfg, a, "cpu")
    assert pr["status"] == "ok" and pr["nonzero_params"] < pr["params"], pr.get("error")


def test_one_teacher_in_a_job_is_what_it_always_was(tmp_path, monkeypatch):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    _seeds(a, cfg, n=1)
    seen, real_fit = [], rj.fit

    def fit(model, tr, es, tcfg, Q, device, teacher_pred=None, **kw):
        seen.append(teacher_pred)
        return real_fit(model, tr, es, tcfg, Q, device, teacher_pred=teacher_pred, **kw)

    monkeypatch.setattr(rj, "fit", fit)
    res = rj.run_job({"id": "d1", "tier": "nano", "teacher": "s0", "seed": 5}, cfg, a, "cpu")
    assert res["status"] == "ok", res.get("error")
    ds, folds, _ = rj.prepare(cfg, res["model"]["lookback"])
    for k, f in enumerate(folds):
        want = predict(rj.load_model(a / "artifacts" / "s0" / f"fold{k}.pt"), ds.X.subset(f.train), ds.tab[f.train], "cpu")
        assert np.array_equal(seen[k], want)   # the teacher's own forecasts, bit for bit


@pytest.mark.leakage
def test_several_teachers_must_all_be_runs_of_this_versions_bars_and_folds(tmp_path):
    """Fold model k of a teacher is clean for a student's fold k only if the teacher had the same bars
    and folds: a run of another evaluation version, or of other bars, may have been fitted on rows that
    are validation rows here, and its forecasts would carry them into the student. Such a teacher in a
    list is refused, and so is anything that is not a finished run in results/."""
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    runs = _seeds(a, cfg)

    def refused(teacher=("s0", "s1", "s2"), **member):
        if member:
            (a / "results" / "s2.json").write_text(json.dumps({**runs[2], **member}))
        res = rj.run_job({"id": "m1", "tier": "nano", "teacher": list(teacher)}, cfg, a, "cpu")
        (a / "results" / "s2.json").write_text(json.dumps(runs[2]))
        assert res["status"] == "error" and "teacher" in res["error"], res
        assert rj.artifact_dir("m1", a) is None   # nothing was trained
        return res["error"]

    assert "evaluation version" in refused(eval_version="other")
    assert "other bars" in refused(data_hash="0" * 12)
    assert "evaluation version" in refused(status="error")
    assert "evaluation version" in refused(status="measured")
    assert "one model per fold" in refused(folds=runs[2]["folds"][:2])
    (a / "results" / "s2.json").unlink()
    assert "results/" in refused()
    (a / "results" / "s2.json").write_text(json.dumps(runs[2]))
    # A list is 2 to 8 different plain run ids; an empty list is not "no teacher".
    for bad in ([], ["s0"], ["s0", "s0"], ["s0", "../s1"], ["s0", 3], [f"s{i}" for i in range(9)]):
        assert "list of 2 to 8" in refused(bad)
    kept = (a / "artifacts" / "s1" / "fold0.pt").read_bytes()
    (a / "artifacts" / "s1" / "fold0.pt").unlink()
    assert "not on this machine" in refused()
    (a / "artifacts" / "s1" / "fold0.pt").write_bytes(kept)
    # An ensemble or an int8 measurement trains nothing and takes no teachers.
    for other in ({"ensemble": ["s0", "s2"]}, {"quantize": "dynamic", "init_from": "s0"}):
        res = rj.run_job({"id": "m1", "tier": "nano", "teacher": ["s0", "s2"], **other}, cfg, a, "cpu")
        assert res["status"] == "error", res


def test_the_worker_waits_for_every_teacher_and_keeps_a_teacher_set_through_reruns(tmp_path):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    runs = _seeds(a, cfg)
    ids = [r["id"] for r in runs]
    job = {"id": "m1", "tier": "nano", "kind": "distill", "teacher": ids, "seed": 5}
    assert W.runnable(job, cfg, ["nano"], 0.0, a)
    assert not W.runnable({**job, "teacher": [*ids, "nowhere"]}, cfg, ["nano"], 0.0, a)
    assert not W.runnable({**job, "teacher": []}, cfg, ["nano"], 0.0, a)
    assert not W.runnable({**job, "teacher": ["s0", 7]}, cfg, ["nano"], 0.0, a)
    assert W.runnable({**job, "teacher": "s0"}, cfg, ["nano"], 0.0, a)
    assert not W.runnable({**job, "teacher": "nowhere"}, cfg, ["nano"], 0.0, a)
    assert not W.runnable({**job, "init_from": ["s0", "s1"]}, cfg, ["nano"], 0.0, a)   # a parent is one run
    res = rj.run_job(job, cfg, a, "cpu")
    assert res["status"] == "ok", res.get("error")
    allr = [*runs, res]
    # A seed re-run and a mutation of such a run keep its teachers; the configuration is the same one.
    again = W.rerun(res, allr, cfg, a)
    assert again["teacher"] == ids and W.signature(again, cfg, seed=False) == W.signature(job, cfg, seed=False)
    assert W.recipe(res, allr, cfg, a)["teacher"] == ids
    # Results are worker-written data: a teacher list that names anything but finished runs here is not taken over.
    for bad in ([*ids, "nowhere"], ["s0"], ["s0", "s0"], ["s0", 3], [], {"s0": 1}):
        forged = {**res, "job": {**job, "teacher": bad}}
        assert W.rerun(forged, allr, cfg, a) is None and "teacher" not in W.recipe(forged, allr, cfg, a)
    assert W.signature({**job, "teacher": ids[:2]}, cfg) != W.signature(job, cfg)
