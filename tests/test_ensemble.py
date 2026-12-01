"""Ensemble measurement jobs (``ensemble:`` in a job file): they average finished runs fold by fold,
score the average on the same validation rows, never train and never compete."""
import json
import random

import numpy as np
import pytest
import yaml
from test_loop import _setup

from forecast.evaluation import metrics as M
from forecast.loop import run_job as rj
from forecast.loop.leaderboard import ENSEMBLE_HELPS, champions, ensembles, load_results, render
from forecast.loop.worker import Git, runnable, step
from forecast.training.trainer import predict


def _seeds(a, cfg, n=3, tier="nano", **extra):
    """n finished runs of one recipe with their results in ``results/``, as a worker leaves them."""
    out = []
    for s in range(n):
        r = rj.run_job({"id": f"s{s}", "tier": tier, "seed": 10 + s, **extra}, cfg, a, "cpu")
        assert r["status"] == "ok", r.get("error")
        r["finished"] = f"2026-12-01T00:00:0{s}+00:00"
        (a / "results" / f"s{s}.json").write_text(json.dumps(r))
        out.append(r)
    return out


def test_an_ensemble_job_scores_the_mean_forecast_of_its_members_and_never_competes(tmp_path):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    runs = _seeds(a, cfg)
    ids = [r["id"] for r in runs]
    res = rj.run_job({"id": "e1", "tier": "nano", "kind": "ensemble", "ensemble": ids}, cfg, a, "cpu")
    assert res["status"] == "measured", res.get("error")
    e = res["ensemble"]
    assert e["n"] == 3 and [m["id"] for m in e["members"]] == ids
    # Each member alone, scored here from its float16 checkpoints: its own recorded score, to rounding.
    for m, r in zip(e["members"], runs, strict=True):
        assert abs(m["score"] - r["score"]) < 1e-3 and m["recorded_score"] == r["score"] and m["seed"] == r["job"]["seed"]
        assert abs(m["ret_model"] - r["pinball"]["ret_model"]) < 1e-3
    # The result's own loss is that of the averaged quantiles, fold model k of every member on fold k's rows.
    ds, folds, dhash = rj.prepare(cfg, runs[0]["model"]["lookback"])
    Q = list(cfg["task"]["quantiles"])
    rows = []
    for k, f in enumerate(folds):
        X, tab = ds.X.subset(f.val), ds.tab[f.val]
        ps = [predict(rj.load_model(a / "artifacts" / i / f"fold{k}.pt"), X, tab, "cpu") for i in ids]
        rows.append(M.pinball_rows(ds.y[f.val], np.mean(ps, axis=0), Q))
    want = np.concatenate(rows)
    assert res["pinball"]["ret_model"] == pytest.approx(float(want[..., 0].mean()), rel=1e-5)
    assert res["pinball"]["vol_model"] == pytest.approx(float(want[..., 1].mean()), rel=1e-5)
    assert res["data_hash"] == dhash and [f["n_val"] for f in res["folds"]] == [len(f.val) for f in folds]
    # Same baselines as its members; the gain over the mean member cannot be negative (convex loss).
    assert res["pinball"]["ret_baseline"] == pytest.approx(runs[0]["pinball"]["ret_baseline"])
    assert e["change"]["score"] == pytest.approx(res["score"] - e["mean_member"]["score"], abs=1e-9)
    assert e["change"]["score"] >= -1e-7 and e["change"]["ret_loss"] <= 1e-7 and e["change"]["vol_loss"] <= 1e-7
    best = max(e["members"], key=lambda m: m["score"])
    assert e["best_member"] == best["id"] and e["vs_best"]["score"] == pytest.approx(res["score"] - best["score"], abs=1e-9)
    assert len(e["vs_best"]["dm_ret"]) == 2
    # What a device would hold is all of them: sizes are sums, and the tier is asked of the sum.
    assert res["params"] == sum(r["params"] for r in runs) and res["onnx_bytes"] == sum(r["onnx_bytes"] for r in runs)
    assert res["train"] == {} and res["model"] == runs[0]["model"]
    assert rj.artifact_dir("e1", a) is None                      # no checkpoints: never a parent or teacher
    assert sorted(p.name for p in (a / "artifacts" / "s0").iterdir()) == ["fold0.pt", "fold1.pt", "fold2.pt", "model.onnx"]
    # Never a champion, whatever it scored; shown on the board as a measurement only.
    (a / "results" / "e1.json").write_text(json.dumps({**res, "finished": "2026-12-01T01:00:00+00:00"}))
    allr = load_results(a)
    champ = champions(allr)["nano"]["id"]
    assert champ in ids and champions([*allr, dict(res, score=9.0)])["nano"]["id"] == champ
    board = render(allr)
    assert "1 ensemble measurements" in board and "int8 measurements" not in board and "0 failed" in board
    assert "## Ensembles of finished runs" in board and "| nano | e1 | 3 |" in board
    row = ensembles(allr)[0]
    assert row["members"] == ids and row["change"] == pytest.approx(e["change"]["score"])
    assert row["helps"] == (row["change"] >= 0.002 and row["vs_best"] >= 0)


def test_members_of_different_lookbacks_each_read_their_own_window(tmp_path):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    short = _seeds(a, cfg, n=1)[0]
    long = rj.run_job({"id": "l0", "tier": "nano", "seed": 3, "model": {"lookback": 64}}, cfg, a, "cpu")
    assert long["status"] == "ok", long.get("error")
    (a / "results" / "l0.json").write_text(json.dumps(long))
    res = rj.run_job({"id": "e1", "tier": "nano", "ensemble": ["s0", "l0"]}, cfg, a, "cpu")
    assert res["status"] == "measured", res.get("error")
    by = {m["id"]: m for m in res["ensemble"]["members"]}
    assert abs(by["s0"]["score"] - short["score"]) < 1e-3 and abs(by["l0"]["score"] - long["score"]) < 1e-3


@pytest.mark.leakage
def test_an_ensemble_takes_only_runs_trained_on_this_versions_bars_and_folds(tmp_path):
    """Fold model k of a run is clean for fold k's validation rows only if the run had the same bars and
    folds. A run of another evaluation version, or of other bars, may have trained on rows that are
    validation rows here, so it is refused; so is anything that is not a finished run in results/."""
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    runs = _seeds(a, cfg)

    def refused(job=None, **member):
        if member:
            (a / "results" / "s2.json").write_text(json.dumps({**runs[2], **member}))
        res = rj.run_job({"id": "e1", "tier": "nano", "ensemble": ["s0", "s1", "s2"], **(job or {})}, cfg, a, "cpu")
        (a / "results" / "s2.json").write_text(json.dumps(runs[2]))
        assert res["status"] == "error" and "ensemble" in res["error"], res
        return res["error"]

    assert "evaluation version" in refused(eval_version="other")
    assert "other bars" in refused(data_hash="0" * 12)
    assert "evaluation version" in refused(status="error")
    assert "evaluation version" in refused(status="measured")
    assert "one model per fold" in refused(folds=runs[2]["folds"][:2])
    (a / "results" / "s2.json").unlink()
    res = rj.run_job({"id": "e1", "tier": "nano", "ensemble": ["s0", "s1", "s2"]}, cfg, a, "cpu")
    assert res["status"] == "error" and "results/" in res["error"]
    (a / "results" / "s2.json").write_text(json.dumps(runs[2]))
    # It measures, it does not train; and the list is a list of plain, different run ids.
    for bad in ({"teacher": "s0"}, {"init_from": "s0"}, {"sparsity": 0.3}):
        refused(job=bad)
    for ids in (["s0"], ["s0", "s0"], "s0", ["s0", "../s1"], ["s0", 5], [f"s{i}" for i in range(9)]):
        res = rj.run_job({"id": "e1", "tier": "nano", "ensemble": ids}, cfg, a, "cpu")
        assert res["status"] == "error" and "ensemble" in res["error"], res
    # The validation rows of every fold lie after everything any member's fold model was fitted on.
    ds, folds, _ = rj.prepare(cfg, runs[0]["model"]["lookback"])
    for f in folds:
        assert max(ds.t_end[f.train].max(), ds.t_end[f.es].max()) < ds.t[f.val].min()
    # A member whose checkpoints are not on this machine: the job fails cleanly, and a worker leaves it queued.
    job = {"id": "e1", "tier": "nano", "ensemble": ["s0", "s1", "s2"]}
    assert runnable(job, cfg, ["nano"], 0.0, a)
    (a / "artifacts" / "s1" / "fold0.pt").unlink()
    assert not runnable(job, cfg, ["nano"], 0.0, a)
    res = rj.run_job(job, cfg, a, "cpu")
    assert res["status"] == "error" and "not on this machine" in res["error"]


def test_a_worker_runs_a_queued_ensemble_job_and_goes_on(tmp_path):
    a, _ = _setup(tmp_path)
    ga = Git(a, "loop")
    rng = random.Random(1)
    done = [step("wa", ["nano"], ga, rng, repo=a, device="cpu", allow_cpu=True) for _ in range(2)]
    assert all(" ok " in d for d in done), done
    ids = sorted(r["id"] for r in load_results(a))
    (a / "jobs" / "queued" / "e1.yaml").write_text(yaml.safe_dump(
        {"id": "e1", "tier": "nano", "kind": "ensemble", "ensemble": ids}))
    assert ga.publish("queue", ["jobs"])
    assert step("wa", ["nano"], ga, rng, repo=a, device="cpu", allow_cpu=True).endswith("e1 measured")
    assert not (a / "models" / "e1").exists()
    assert " ok " in step("wa", ["nano"], ga, rng, repo=a, device="cpu", allow_cpu=True)


def test_the_board_takes_only_well_formed_ensembles_and_judges_them_by_the_limits_fixed_beforehand():
    """Results are worker-written data, and the limits were written down before the first real number."""
    assert ENSEMBLE_HELPS == {"nano": 0.002, "mid": 0.002, "large": 0.001}

    def run(i, tier, version=3):
        return {"id": i, "status": "ok", "fits_tier": True, "tier": tier, "score": 0.004, "eval_version": version,
                "skill_ret": 0.001, "skill_vol": 0.007, "dm": {"all": [0.0, 0.5]}, "params": 20000, "onnx_bytes": 90000,
                "cpu_ms_per_forecast": 0.1, "peak_vram_gb": 0.5, "job": {"seed": 1}, "model": {"d_model": 8}, "train": {}}

    def ens(i, tier, members, change, vs_best, version=3, **over):
        return {"id": i, "status": "measured", "tier": tier, "eval_version": version, "score": 0.004 + change,
                "skill_ret": 0.001, "skill_vol": 0.007, "params": 60000, "cpu_ms_per_forecast": 0.3, "fits_tier": False,
                "finished": i, "ensemble": {"members": [{"id": m} for m in members], "mean_member": {"score": 0.004},
                                            "change": {"score": change}, "vs_best": {"score": vs_best}}, **over}

    res = [run("a", "nano"), run("b", "nano"), run("c", "large"), run("d", "large"), run("old", "nano", 2),
           ens("e1", "nano", ["a", "b"], 0.0025, 0.0005), ens("e2", "nano", ["a", "b"], 0.0025, -0.0001),
           ens("e3", "nano", ["a", "b"], 0.0019, 0.001), ens("e4", "large", ["c", "d"], 0.001, 0.0, fits_tier=True),
           ens("x1", "nano", ["a", "old"], 0.01, 0.01), ens("x2", "nano", ["a"], 0.01, 0.01),
           ens("x3", "nano", ["a", "b"], float("nan"), 0.01), ens("x4", "nano", ["a", "b | c"], 0.01, 0.01),
           ens("x5", "nano", ["a", "b"], 0.01, 0.01, version=2), ens("x6 | y", "nano", ["a", "b"], 0.01, 0.01),
           ens("x7", "nano", ["a", "b"], True, 0.01)]
    rows = ensembles(res, 3)
    assert [(m["id"], m["helps"], m["fits"]) for m in rows] == [
        ("e1", True, False), ("e2", False, False), ("e3", False, False), ("e4", True, True)]
    board = render(res, 3)
    assert "x1" not in board and "| nano | e1 | 2 |" in board
