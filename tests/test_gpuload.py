"""GPU load and the split of a job's minutes are measurements: they must never change or fail a job."""
import time

import pytest
import yaml
from test_loop import _setup

from forecast.loop import run_job as rj
from forecast.utils import gpuload
from forecast.utils.gpuload import GpuLoad, summary


@pytest.fixture(autouse=True)
def _fresh_readers(monkeypatch):
    monkeypatch.setattr(gpuload, "_dead", set())


def _boom() -> float:
    raise FileNotFoundError("no nvidia-smi here")


def _sample(readers, seconds: float = 0.15) -> GpuLoad:
    with GpuLoad("cuda", readers=readers) as load:
        time.sleep(seconds)
    return load


def test_load_is_the_mean_and_peak_of_the_readings():
    values = iter([40.0, 80.0] * 10_000)
    load = _sample([("fake", lambda: next(values), 0.002)])
    st = load.stats()
    assert load.source == "fake" and st["gpu_util_samples"] == len(load.samples) >= 2
    assert st["gpu_util_peak"] == 80.0 and 40.0 <= st["gpu_util_mean"] <= 80.0
    n = len(load.samples)
    time.sleep(0.05)
    assert len(load.samples) == n          # the thread stopped with the block


def test_a_reader_that_fails_or_talks_nonsense_is_dropped_for_good():
    calls = {"bad": 0, "silly": 0}

    def bad() -> float:
        calls["bad"] += 1
        return _boom()

    def silly() -> float:
        calls["silly"] += 1
        return 250.0                       # percent of what?

    readers = [("bad", bad, 0.002), ("silly", silly, 0.002), ("good", lambda: 55.0, 0.002)]
    load = _sample(readers)
    assert load.source == "good" and load.stats()["gpu_util_mean"] == 55.0
    assert calls == {"bad": 1, "silly": 1} and gpuload._dead == {"bad", "silly"}
    _sample(readers)                       # the next fold does not ask them again
    assert calls == {"bad": 1, "silly": 1}


def test_no_reader_no_fields_and_no_error():
    load = _sample([("bad", _boom, 0.002)], seconds=0.05)
    assert load.stats() == {} and load.source is None
    assert _sample([], seconds=0.0).stats() == {}
    cpu = GpuLoad("cpu", readers=[("good", lambda: 55.0, 0.002)])
    with cpu:
        time.sleep(0.02)
    assert cpu.stats() == {} and cpu._thread is None   # nothing is even started on a CPU run
    assert summary([{"epochs": 1}, {}], None) is None


def test_summary_weights_folds_by_their_readings():
    folds = [{"gpu_util_mean": 20.0, "gpu_util_peak": 30.0, "gpu_util_samples": 1},
             {"gpu_util_mean": 80.0, "gpu_util_peak": 99.0, "gpu_util_samples": 3}, {"epochs": 2}]
    assert summary(folds, "nvml") == {"mean": 65.0, "peak": 99.0, "samples": 4, "source": "nvml"}


def test_default_readers_never_raise_on_a_machine_without_a_gpu():
    with GpuLoad("cuda") as load:          # whatever this machine has or lacks: stats or nothing
        time.sleep(0.01)
    assert isinstance(load.stats(), dict)


def test_result_says_where_the_minutes_went_and_training_is_unchanged_by_the_sampling(tmp_path, monkeypatch):
    a, _ = _setup(tmp_path)
    cfg = rj.load_cfg(a)
    job = {"id": "g0", "tier": "nano", "seed": 5}
    plain = rj.run_job(dict(job), cfg, a, "cpu")
    assert plain["status"] == "ok", plain.get("error")
    # A CPU run: the split of the minutes is there, GPU load is not.
    phases = plain["minutes_by_phase"]
    assert tuple(phases) == rj.PHASES and all(v >= 0 for v in phases.values())
    assert sum(phases.values()) <= plain["minutes"] + 0.01 * len(phases)
    assert "gpu_util" not in plain and not any(k.startswith("gpu_util") for f in plain["folds"] for k in f)
    assert all(0 <= f["es_seconds"] <= f["seconds"] + 0.1 for f in plain["folds"])
    # The same job with a GPU that can be read: the fields appear and not one number of the result moves.
    monkeypatch.setattr(rj, "GpuLoad", lambda device: GpuLoad("cuda", readers=[("fake", lambda: 37.0, 0.001)]))
    seen = rj.run_job({**job, "id": "g1"}, cfg, a, "cpu")
    assert seen["status"] == "ok", seen.get("error")
    assert seen["gpu_util"]["mean"] == 37.0 and seen["gpu_util"]["source"] == "fake"
    assert seen["gpu_util"]["samples"] == sum(f["gpu_util_samples"] for f in seen["folds"])
    for key in ("score", "pinball", "dm", "coverage_80", "rank_ic_h1", "params"):
        assert seen[key] == plain[key], key
    assert [f["es_pinball"] for f in seen["folds"]] == [f["es_pinball"] for f in plain["folds"]]
    # And with a reader that only ever fails, the job still finishes, without the fields.
    monkeypatch.setattr(rj, "GpuLoad", lambda device: GpuLoad("cuda", readers=[("bad", _boom, 0.001)]))
    blind = rj.run_job({**job, "id": "g2"}, cfg, a, "cpu")
    assert blind["status"] == "ok" and "gpu_util" not in blind and blind["score"] == plain["score"]
    assert yaml.safe_dump(blind["minutes_by_phase"])      # plain numbers, serialisable
