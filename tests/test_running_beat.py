"""A worker inside a job says so: ``worker.Beat`` and what ``health`` reads from it.

Backlog 'Model variants', item q. pc-5070ti went silent in the middle of a claim on three evenings and
the branch could not say whether the machine was off or the job hung: a worker wrote its heartbeat
between jobs only. Now a thread beside ``run_job`` pushes ``loop/running/<name>.json`` once the job is
an hour old, then hourly, as a commit built on the remote branch without touching the working tree.
"""
import json
import random
import threading
import time
from datetime import UTC, datetime

import yaml
from test_health import NOW, _iso, _repo, _report, _tiers
from test_loop import _git_out, _log, _setup

from forecast.loop import health, worker
from forecast.loop.worker import Beat, Git, push_file, step


def _wait(cond, seconds=60.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_a_worker_inside_a_slow_job_pushes_a_heartbeat_and_its_working_tree_never_moves(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    remote = tmp_path / "remote.git"
    ga, gb = Git(a, "loop"), Git(b, "loop")
    monkeypatch.setattr(worker, "BEAT_MINUTES", 0.3 / 60)         # "an hour" is 0.3 s in this test
    monkeypatch.setattr(worker, "BEAT_RETRY_MINUTES", 0.1 / 60)
    real, mid = worker.run_job, {}

    def beats() -> int:
        return sum(s == "loop: wa heartbeat (running q1)" for s in _log(remote))

    def slow(job, cfg, repo, device):
        """The job, made slow on purpose: it does not start before two heartbeats are on the remote,
        with another machine's push (new code, as the planner's would be) between them."""
        mid["head"], mid["status"] = _git_out(a, "rev-parse", "HEAD"), _git_out(a, "status", "--porcelain")
        assert _wait(lambda: beats() >= 1), "no heartbeat from inside the job"
        gb.sync()
        mid["first"] = json.loads((b / "loop" / "running" / "wa.json").read_text())
        (b / "src").mkdir()
        (b / "src" / "new_code.py").write_text("x = 1\n")
        assert gb.publish("planner: new code while the job runs", ["src"])
        n = beats()
        assert _wait(lambda: beats() > n), "no heartbeat after another machine pushed"
        mid["log"] = _log(remote)
        # Nothing of this reached the running worker's checkout: not HEAD, not the index, not a file.
        assert _git_out(a, "rev-parse", "HEAD") == mid["head"]
        assert _git_out(a, "status", "--porcelain") == mid["status"]
        assert not (a / "src").exists() and not (a / "loop" / "running").exists()
        return real(job, cfg, repo, device)

    monkeypatch.setattr(worker, "run_job", slow)
    s = step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True)
    assert s.startswith("loop: wa q1 ok tier=nano"), s   # the result is published on top of all of it
    assert not any(t.name == "beat" for t in threading.enumerate())   # the thread ended with the job

    first = mid["first"]
    assert set(first) == {"worker", "seen", "state", "job", "since", "minutes", "started"}
    assert (first["worker"], first["state"], first["job"], first["minutes"]) == ("wa", "running", "q1", 0)
    assert datetime.fromisoformat(first["seen"]).tzinfo is not None and first["since"] <= first["seen"]
    # heartbeat, the other machine's commit, heartbeat: each built on what the remote was then
    i = mid["log"].index("planner: new code while the job runs")
    assert mid["log"][i - 1] == mid["log"][i + 1] == "loop: wa heartbeat (running q1)"
    assert "loop: wa claims q1" in mid["log"][i + 1:]
    # a heartbeat commit changes its one file and nothing else
    for sha in _git_out(remote, "log", "--format=%H", "--grep", "heartbeat (running q1)").split():
        assert _git_out(remote, "show", "--format=", "--name-only", sha).split() == ["loop/running/wa.json"]

    gb.sync()
    assert json.loads((b / "results" / "q1.json").read_text())["status"] == "ok"
    assert (b / "jobs" / "done" / "q1.yaml").exists() and not list((b / "jobs" / "running").glob("*.yaml"))
    assert (b / "src" / "new_code.py").exists() and _log(b)[0] == s
    n = beats()
    time.sleep(0.6)
    assert beats() == n   # and none after the job

    # `health` on that branch: the worker's own heartbeat (written with the result) is the newer
    # word, so the file left in loop/running/ says nothing about the present.
    finds, notes = health.check_workers(b, datetime.now(UTC))
    assert finds == [] and not any("inside job" in x for x in notes)


def test_a_job_of_ordinary_length_writes_no_heartbeat_and_no_git_means_no_thread(tmp_path):
    a, b = _setup(tmp_path)
    ga = Git(a, "loop")
    s = step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True)   # BEAT_MINUTES = 60
    assert " ok" in s and not any("heartbeat" in m for m in _log(a))
    assert json.loads((a / "loop" / "workers" / "wa.json").read_text())["beat_minutes"] == worker.BEAT_MINUTES
    assert not (a / "loop" / "running").exists()
    with Beat("wa", Git(a, "loop", enabled=False), "x") as beat:
        assert beat._thread is None
    budgets = [float(t["max_minutes"]) for name in ("loop", "loop_minute") for t in yaml.safe_load(
        (worker.REPO / "configs" / f"{name}.yaml").read_text())["tiers"].values()]
    assert max(budgets) <= worker.BEAT_MINUTES   # a job inside its budget never writes one


def test_the_heartbeat_thread_never_raises_and_a_refused_push_is_tried_again(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    monkeypatch.setattr(worker, "BEAT_MINUTES", 0.05 / 60)
    monkeypatch.setattr(worker, "BEAT_RETRY_MINUTES", 0.05 / 60)
    head = _git_out(a, "rev-parse", "HEAD")
    with Beat("wa", Git(a, "no-such-branch"), "j1") as dead:     # a remote branch that cannot be fetched
        time.sleep(0.5)
    assert dead.pushed == 0 and _git_out(a, "rev-parse", "HEAD") == head and _git_out(a, "status", "--porcelain") == ""
    # push_file itself: False when the remote will not take the commit, and nothing local has changed
    hook = tmp_path / "remote.git" / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    assert push_file(Git(a, "loop"), "loop/running/wa.json", "{}\n", "m") is False
    hook.unlink()
    assert push_file(Git(a, "loop"), "loop/running/wa.json", "{}\n", "m") is True
    n = len(_log(tmp_path / "remote.git"))
    assert push_file(Git(a, "loop"), "loop/running/wa.json", "{}\n", "m") is True     # the same file again:
    assert len(_log(tmp_path / "remote.git")) == n                                     # no empty commit
    assert _git_out(a, "rev-parse", "HEAD") == head and _git_out(a, "status", "--porcelain") == ""
    assert _git_out(tmp_path / "remote.git", "show", "loop:loop/running/wa.json") == "{}\n"


def _beat(repo, name, hours_ago, job="m1", minutes=120, **over):
    (repo / "loop" / "running").mkdir(parents=True, exist_ok=True)
    (repo / "loop" / "running" / f"{name}.json").write_text(json.dumps(
        {"worker": name, "seen": _iso(hours_ago), "state": "running", "job": job, "since": _iso(hours_ago + 1),
         "minutes": minutes, **over}))


def test_health_tells_a_job_that_hangs_from_a_machine_that_is_off(tmp_path):
    workers = {w: {"seen": _iso(8), "beat_minutes": 60.0} for w in ("off", "hung", "died", "old", "odd")}
    workers["before"] = {"seen": _iso(8)}                      # its code is from before this item
    workers["busy"] = {"seen": _iso(2)}
    repo = _repo(tmp_path, workers=workers)
    _beat(repo, "hung", 0.5, job="m1", minutes=450)            # still speaking from inside the job
    _beat(repo, "died", 5.0, job="m2", minutes=180)            # spoke from inside the job, then stopped
    _beat(repo, "old", 9.0, job="m3")                          # older than its own heartbeat: a job long over
    _beat(repo, "odd", 0.5, job="rm -rf / ; $(x)", minutes=5)  # worker-written: not an id, so not read
    _beat(repo, "busy", 0.2, job="m4", minutes=70)
    finds, notes = health.check_workers(repo, NOW)
    by = {f.split()[1]: f for f in finds}
    assert set(by) == {"off", "hung", "died", "old", "odd", "before"} and all("last seen 8.0 h ago" in f for f in finds)
    for w in ("off", "old", "odd"):
        assert by[w].endswith("no heartbeat from inside a job since (it writes one after 60 min in a job): "
                              "the machine is off, asleep or offline")
    assert by["before"].endswith("the branch cannot tell which") and "off, asleep or offline" not in by["before"]
    assert "ALIVE inside job m1: heartbeat from inside it 30 min ago, 450 min into the job" in by["hung"]
    assert "last word came from inside job m2 at " in by["died"] and "the machine stopped after that" in by["died"]
    assert "rm -rf" not in " ".join(finds + notes)
    assert [n for n in notes if "busy" in n] == [
        "workers: busy is inside job m4, 70 min into it (heartbeat from inside the job 12 min ago): longer than "
        "any tier's budget; see the claim in jobs/running/"]
    # other shapes that are not a heartbeat from inside a job
    for bad in ({"seen": "2026-12-02T11:30:00"}, {"state": "idle"}, {"minutes": True}, {"minutes": "many"}, {"job": 7}):
        _beat(repo, "hung", 0.5, **bad)
        assert health.running_beat(repo, "hung") is None
    (repo / "loop" / "running" / "hung.json").write_text("[1, 2")
    assert health.running_beat(repo, "hung") is None and health.running_beat(repo, "../x") is None


def test_an_overdue_claim_says_whether_its_worker_is_alive_inside_it(tmp_path):
    running = [{"id": "n1", "tier": "nano", "worker": "w1"}, {"id": "n2", "tier": "nano", "worker": "w2"},
               {"id": "n3", "tier": "nano", "worker": "w3"}, {"id": "n4", "tier": "nano", "worker": "w4"}]
    repo = _repo(tmp_path, running=running, workers={w: {"seen": _iso(2.7)} for w in ("w1", "w2", "w3", "w4")})
    _tiers(repo)
    _beat(repo, "w1", 0.25, job="n1", minutes=135)     # alive in this job
    _beat(repo, "w2", 0.25, job="other", minutes=135)  # a heartbeat from another job says nothing about n2
    _beat(repo, "w3", 2.6, job="n3", minutes=6)        # older than the claim (2.5 h): not from this run of it
    finds, _ = _report(repo, claimed_hours_ago=2.5)
    by = {f.split()[1]: f for f in finds if f.startswith("running: ")}
    assert "but the worker is ALIVE inside it (heartbeat from inside this job 15 min ago, 135 min into it)" in by["n1.yaml"]
    for name in ("n2.yaml", "n3.yaml", "n4.yaml"):
        assert "no heartbeat since: the machine stopped or the job hangs" in by[name]
    _beat(repo, "w1", 2.2, job="n1", minutes=18)       # spoke from inside it once, 2.2 h ago, then nothing
    by = {f.split()[1]: f for f in _report(repo, claimed_hours_ago=2.5)[0] if f.startswith("running: ")}
    assert "its last heartbeat from inside this job was at " in by["n1.yaml"] and "the machine stopped after that" in by["n1.yaml"]
    # past the 3-hour limit: the claim is still to be moved, and the finding says what that will not do
    _beat(repo, "w1", 0.25, job="n1", minutes=200)
    by = {f.split()[1]: f for f in _report(repo, claimed_hours_ago=3.5)[0] if f.startswith("running: ")}
    assert "limit 3 h: move it back to queued/; the worker is still ALIVE inside it" in by["n1.yaml"]
    assert by["n2.yaml"].endswith("limit 3 h: move it back to queued/")
