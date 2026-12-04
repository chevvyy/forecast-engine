"""A heartbeat says when its worker process began, and ``health`` reads a silence by it.

Backlog 'Model variants', item r. pc-5070ti went silent in the middle of a claim on the evenings of 1,
2 and 3 December 2026. Item q tells a hung job from a silent machine; it cannot tell a machine that
SLEPT (the process is the same one afterwards) from a worker that was started again. ``worker.STARTED``
is in every heartbeat now; a process that began before a claim and still speaks after the silence
lived through it.
"""
import json
import os
import random
import subprocess
from datetime import UTC, datetime, timedelta

import yaml
from test_loop import _git, _git_out, _setup

from forecast.loop import health, worker
from forecast.loop.worker import Beat, Git, pulse, step


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def _commit_at(repo, when: datetime, subject: str, files: dict[str, str]) -> None:
    """A commit dated ``when`` (as a worker's would have been then), pushed to the remote."""
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    env = {**os.environ, "GIT_AUTHOR_DATE": _iso(when), "GIT_COMMITTER_DATE": _iso(when)}
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", subject], cwd=repo, check=True, env=env)
    _git(repo, "push", "-q", "origin", "loop")


def _silence(notes: list[str]) -> str:
    return next(n for n in notes if "went silent in the middle of a claim" in n)


def test_a_real_worker_that_lived_through_a_silence_is_told_from_one_started_again(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    claim = {"id": "old1", "tier": "nano", "kind": "train", "worker": "wa"}
    # Five hours ago wa claimed a job and nothing came after: the silence. It is open, so nothing is said of it.
    _commit_at(b, now - timedelta(hours=5), "loop: wa claims old1", {"jobs/running/old1.yaml": yaml.safe_dump(claim)})
    open_note = _silence(health.check_history(b, now))
    assert "old1 claimed" in open_note and "still open" in open_note
    assert "LIVED" not in open_note and "NEW worker" not in open_note

    # The same process comes back (it began an hour before the claim) and runs its next job for real.
    lived = now - timedelta(hours=6)
    monkeypatch.setattr(worker, "STARTED", _iso(lived))
    ga = Git(a, "loop")
    s = step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True)
    assert s.startswith("loop: wa q1 ok"), s
    hb = json.loads((a / "loop" / "workers" / "wa.json").read_text())
    assert hb["started"] == _iso(lived) and datetime.fromisoformat(hb["started"]).tzinfo is not None
    after = datetime.now(UTC) + timedelta(seconds=5)
    assert health.started_after(a, "wa", now - timedelta(hours=1)) == lived   # read from git, not the file
    note = _silence(health.check_history(a, after))
    assert "old1 claimed" in note and "no result followed; the worker process LIVED through it" in note
    assert f"started {lived:%m-%d %H:%M} UTC, before the claim" in note and "NEW worker" not in note

    # The findings are untouched by it, and so is every other note.
    assert not any("LIVED" in f for f in health.check_workers(a, after)[0])


def test_a_worker_started_again_after_the_claim_is_named_as_a_new_process(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    claim = {"id": "old1", "tier": "nano", "kind": "train", "worker": "wa"}
    _commit_at(b, now - timedelta(hours=5), "loop: wa claims old1", {"jobs/running/old1.yaml": yaml.safe_dump(claim)})
    fresh = now - timedelta(seconds=30)                       # the bootstrap was run again half a minute ago
    monkeypatch.setattr(worker, "STARTED", _iso(fresh))
    ga = Git(a, "loop")
    worker.recover("wa", ga, a)                               # what a new process does first: hand old1 back
    assert "loop: wa recovers interrupted jobs" in _git_out(a, "log", "--format=%s")
    statuses = [step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True) for _ in range(2)]
    assert all(" ok" in s for s in statuses), statuses
    note = _silence(health.check_history(a, datetime.now(UTC) + timedelta(seconds=5)))
    assert "old1 claimed" in note and "a NEW worker process came back" in note and "LIVED" not in note


def test_every_kind_of_heartbeat_carries_the_start_and_an_idle_one_replaces_an_old_one(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    ga = Git(a, "loop")
    now = datetime.now(UTC).replace(microsecond=0)
    # the heartbeat on the branch is from another process of this worker, two hours ago
    old = {"worker": "wa", "seen": _iso(now - timedelta(hours=2)), "started": _iso(now - timedelta(days=3)), "last": "x ok"}
    _commit_at(b, now - timedelta(hours=2), "loop: wa x ok", {"loop/workers/wa.json": json.dumps(old)})
    monkeypatch.setattr(worker, "STARTED", _iso(now - timedelta(minutes=10)))
    assert pulse("wa", ga, a, "idle: GPU busy", {}) is True
    hb = json.loads((a / "loop" / "workers" / "wa.json").read_text())
    assert hb["state"] == "idle" and hb["started"] == worker.STARTED and hb["last"] == "x ok"
    beat = Beat("wa", ga, "j1").content(now)
    assert beat["started"] == worker.STARTED and beat["state"] == "running"
    assert set(hb) >= {"worker", "seen", "started"} and not any(k in beat for k in ("detail", "last"))
    # a heartbeat from inside a job counts as the first word after a silence too, when it is the newer one
    assert Beat("wa", ga, "j1").push()
    ga.sync()
    assert health.started_after(a, "wa", now - timedelta(minutes=1)) == now - timedelta(minutes=10)


def test_the_start_is_read_defensively_and_says_nothing_when_it_cannot_know(tmp_path):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    t0 = now - timedelta(hours=30)
    for k, text in enumerate([
            json.dumps({"worker": "wa", "seen": _iso(t0), "last": "old code"}),                       # no `started`
            "{not json",
            json.dumps(["a", "list"]),
            json.dumps({"worker": "wa", "seen": _iso(t0), "started": "2026-12-01T00:00:00"}),         # naive: no time
            json.dumps({"worker": "wa", "seen": _iso(t0), "started": "$(rm -rf /)\x1b[31m"}),
            json.dumps({"worker": "wa", "seen": "yesterday", "started": _iso(t0)})]):                 # no `seen`: no heartbeat
        when = t0 + timedelta(hours=k)
        _commit_at(b, when, f"loop: wa heartbeat (idle) {k}", {"loop/workers/wa.json": text})
        assert health.started_after(b, "wa", when) is None
    # a commit made in the very second asked for is "at or after" it (the result that ends a silence is one)
    good = t0 + timedelta(hours=10)
    _commit_at(b, good, "loop: wa j ok", {"loop/workers/wa.json": json.dumps(
        {"worker": "wa", "seen": _iso(good), "started": _iso(t0)})})
    assert health.started_after(b, "wa", good) == t0
    assert health.started_after(b, "wa", good - timedelta(hours=1)) == t0
    assert health.started_after(b, "wa", good + timedelta(seconds=1)) is None
    assert health.started_after(b, "wa", now + timedelta(hours=1)) is None        # nothing after
    assert health.started_after(b, "../wa", t0) is None and health.started_after(b, None, t0) is None
    assert health.started_after(tmp_path, "wa", t0) is None                       # no checkout
    (b / "sub").mkdir()
    assert health.started_after(b / "sub", "wa", t0) is None                      # inside one, but not its top

    # the clause itself
    claimed = now - timedelta(hours=10)
    row = {"claimed": claimed, "hours": 4.0, "open": False}
    assert health.lived_through(row, None) == ""
    assert "LIVED" in health.lived_through(row, claimed - timedelta(hours=1))
    assert "LIVED" in health.lived_through(row, claimed)
    assert "NEW worker process" in health.lived_through(row, claimed + timedelta(hours=3.9))
    assert "NEW worker process" in health.lived_through(row, claimed + timedelta(hours=4, minutes=2))
    # a process that began well after the worker was back says nothing about this silence
    assert health.lived_through(row, claimed + timedelta(hours=5)) == ""
    assert health.lived_through({**row, "open": True}, claimed - timedelta(hours=1)) == ""
    # an old-code heartbeat after a silence: the note is the one from before, word for word
    log = [(claimed, "loop: wa claims j"), (claimed + timedelta(hours=4), "loop: wa j ok tier=nano score=+0.0010")]
    notes = health.check_history(b, now, history=lambda r, s: (log, None), started=lambda r, w, t: None)
    assert _silence(notes).endswith("next commit 4.0 h later, its result came late")
    asked = []
    notes = health.check_history(b, now, history=lambda r, s: (log, None),
                                 started=lambda r, w, t: asked.append((w, t)) or claimed - timedelta(hours=2))
    assert asked == [("wa", claimed + timedelta(hours=4))]
    assert "its result came late; the worker process LIVED through it" in _silence(notes)
