"""Silences that follow no claim are counted too.

Backlog 'Model variants', item s. ``health.check_history`` counted silences from claim commits only. A
worker-invented job of a tier with a budget of ``worker.QUIET_CLAIM_MINUTES`` or less has no claim on
the branch, and between jobs there is none either: a machine that sleeps there left no row, so "n
silences in 7 days" was too low. ``health.quiet_gaps`` counts the gaps between a worker's consecutive
commits of any kind that follow no claim, and they get the same ``started`` reading as item r.
"""
import json
import random
from datetime import UTC, datetime, timedelta

from test_loop import _git, _log, _setup
from test_started import _commit_at, _iso

from forecast.loop import health, worker
from forecast.loop.worker import Git, step


def _quiet(notes: list[str]) -> str:
    return next(n for n in notes if "was silent between commits" in n)


def _last_word(repo, when: datetime, started: datetime | None = None) -> None:
    """wa's last commit before the silence: the result of a quiet job, with its heartbeat. No claim."""
    hb = {"worker": "wa", "seen": _iso(when), "last": "j0 ok"}
    if started:
        hb["started"] = _iso(started)
    _commit_at(repo, when, "loop: wa j0 ok tier=nano score=+0.0010", {"loop/workers/wa.json": json.dumps(hb)})


def test_a_silence_after_a_result_is_counted_and_read_by_the_process_start(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    lived = now - timedelta(hours=6)
    _last_word(b, now - timedelta(hours=5), lived)
    # Open: counted, nothing said of the process, and it is no silence "in the middle of a claim".
    notes = health.check_history(b, now)
    note = _quiet(notes)
    assert "wa was silent between commits 1 time(s)" in note and "nothing for 5.0 h, still open" in note
    assert "LIVED" not in note and "NEW worker" not in note
    assert not any("went silent in the middle of a claim" in n for n in notes)

    # The same process comes back and runs the queued job for real (a claim, then its result).
    monkeypatch.setattr(worker, "STARTED", _iso(lived))
    ga = Git(a, "loop")
    s = step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True)
    assert s.startswith("loop: wa q1 ok"), s
    after = datetime.now(UTC) + timedelta(seconds=5)
    notes = health.check_history(a, after)
    note = _quiet(notes)
    assert "1 time(s)" in note and "next commit 5.0 h later; the worker process LIVED through it" in note
    assert f"started {lived:%m-%d %H:%M} UTC, before that commit" in note and "still open" not in note
    # the claim that ended it was answered in time: it is no broken claim, and nothing is counted twice
    assert not any("went silent in the middle of a claim" in n or "dropped" in n for n in notes)
    # notes only: the report's findings do not know of it
    assert not any("silent between commits" in f for f in health.report(a, after)[0])


def test_a_silence_ended_by_a_quiet_job_of_a_new_process_is_named_so(tmp_path, monkeypatch):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    _git(b, "rm", "-q", "jobs/queued/q1.yaml")                  # nothing queued: the worker invents its job
    _last_word(b, now - timedelta(hours=5))
    monkeypatch.setattr(worker, "STARTED", _iso(now - timedelta(seconds=30)))   # the bootstrap was run again
    ga = Git(a, "loop")
    s = step("wa", ["nano"], ga, random.Random(0), repo=a, device="cpu", allow_cpu=True)
    assert " ok" in s, s
    assert not any(" claims " in line for line in _log(a))      # a quiet job: no claim on the branch at all
    notes = health.check_history(a, datetime.now(UTC) + timedelta(seconds=5))
    note = _quiet(notes)
    assert "wa was silent between commits 1 time(s)" in note
    assert "a NEW worker process came back" in note and "after that commit" in note and "LIVED" not in note
    assert not any("went silent in the middle of a claim" in n for n in notes)


def test_gaps_are_counted_once_and_only_for_workers():
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    h = lambda x: t0 + timedelta(hours=x)  # noqa: E731
    log = [
        (h(0), "loop: wa j1 ok tier=nano score=+0.0010"),
        (h(4), "loop: wa claims j2"),                       # 4 h after a result: a quiet gap
        (h(9), "loop: wa j2 ok tier=mid score=+0.0010"),    # 5 h after a CLAIM: broken_claims' row, not ours
        (h(12), "loop: wa heartbeat (idle)"),               # exactly at the limit: not over it
        (h(13), "loop: planner cycle 2026-12-01: log row"),  # the planner is no worker, and ends no gap
        (h(13), "loop: wa is mentioned by a planner commit"),  # ...unless its subject begins like a worker's
        (h(20), "loop: wb j9 ok tier=nano score=-0.0010"),  # wb never claimed: a worker by its heartbeat file
        (h(21), "loop: $(rm -rf /) claims \x1b[31m"),
        (h(30), "loop: wb heartbeat (idle)"),
    ]
    now = h(31)
    gaps = health.quiet_gaps(log, now, 180.0, {"wb", "../x", "planner cycle"})
    assert [(g["worker"], g["claimed"], round(g["hours"], 1), g["open"]) for g in gaps] == [
        ("wa", h(0), 4.0, False), ("wa", h(13), 18.0, True), ("wb", h(20), 10.0, False)]
    # without the heartbeat file wb is not known as a worker; wa is, by its claim
    assert {g["worker"] for g in health.quiet_gaps(log, now, 180.0)} == {"wa"}
    assert health.quiet_gaps([], now, 180.0, {"wa"}) == []
    assert health.quiet_gaps(log, now, 24 * 60.0, {"wb"}) == []
    # the claim's own silence is still the other note's, once
    broken = health.broken_claims(log, now, lambda jid: 90.0)
    assert [(b["id"], round(b["hours"], 1)) for b in broken] == [("j2", 5.0)]


def test_both_notes_stand_side_by_side(tmp_path):
    a, b = _setup(tmp_path)
    (b / "loop" / "workers").mkdir(parents=True, exist_ok=True)
    (b / "loop" / "workers" / "wb.json").write_text("{}")
    (b / "loop" / "workers" / "not a name!.json").write_text("{}")
    assert health.worker_names(b) == {"wb"}
    now = datetime(2026, 12, 2, tzinfo=UTC)
    h = lambda x: now - timedelta(hours=x)  # noqa: E731
    log = [(h(20), "loop: wa claims j1"), (h(15), "loop: wa j1 ok tier=nano score=+0.0010"),
           (h(10), "loop: wa x9 ok tier=nano score=+0.0010"), (h(9), "loop: wb y1 ok tier=nano score=+0.0010")]
    asked = []
    notes = health.check_history(b, now, history=lambda r, s: (log, None),
                                 started=lambda r, w, t: asked.append((w, t)) or h(30))
    claim = next(n for n in notes if "went silent in the middle of a claim" in n)
    assert "wa went silent in the middle of a claim 1 time(s)" in claim and "before the claim" in claim
    quiet = [n for n in notes if "was silent between commits" in n]
    assert len(quiet) == 2 and "wa was silent between commits 2 time(s)" in quiet[0]
    assert "next commit 5.0 h later; the worker process LIVED through it" in quiet[0]
    assert "before that commit" in quiet[0] and "nothing for 10.0 h, still open" in quiet[0]
    assert "wb was silent between commits 1 time(s)" in quiet[1] and "nothing for 9.0 h, still open" in quiet[1]
    assert "times the longest budget of 60 min" in quiet[0]
    # only silences that ended are asked about: the claim's, and wa's first quiet one
    assert asked == [("wa", h(15)), ("wa", h(10))]
    # no gap over the limit: the note is absent and the others are word for word what they were
    short = [(h(20), "loop: wa claims j1"), (h(15), "loop: wa j1 ok tier=nano score=+0.0010")]
    notes = health.check_history(b, h(14), history=lambda r, s: (short, None), started=lambda r, w, t: None)
    assert len(notes) == 1 and notes[0].endswith("next commit 5.0 h later, its result came late")
