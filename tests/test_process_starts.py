"""A worker process that began anew with nothing on the branch to account for it is named.

Backlog 'Model variants', item u (the check of items q to t against pc-5070ti's first day back,
2026-12-05). Its heartbeats carried two values of ``started`` that morning: 09:13 UTC (the end of the
32-hour silence, which the silence note reads as a new process) and 10:31 UTC, between two results
committed twelve minutes apart, with no change of ``src/`` on the branch in between. No note spoke of
the second: the claim notes start from claims and the gap notes from long gaps.
``health.new_processes`` lists such starts; ``check_history`` writes them as a note, never a finding.
"""
import json
from datetime import UTC, datetime, timedelta

from test_loop import _setup
from test_started import _commit_at, _iso

from forecast.loop import health


def _hb(seen: datetime, started: datetime | None) -> str:
    d = {"worker": "wa", "seen": _iso(seen), "beat_minutes": 60.0}
    if started is not None:
        d["started"] = _iso(started)
    return json.dumps(d)


def _anew(notes: list[str]) -> list[str]:
    return [n for n in notes if "process began anew" in n]


def test_a_restart_between_two_results_is_named_on_a_real_remote_and_new_code_or_a_silence_accounts_for_one(tmp_path):
    a, b = _setup(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)

    def at(hours_back: float) -> datetime:
        return now - timedelta(hours=hours_back)

    def result(hours_back: float, jid: str, started: datetime | None) -> None:
        t = at(hours_back)
        _commit_at(b, t, f"loop: wa {jid} ok tier=nano score=+0.0010", {"loop/workers/wa.json": _hb(t, started)})

    p1, p2, p3, p4 = at(30), at(27.95), at(25.9), at(19.9)
    result(29.5, "j1", p1)
    result(28, "j2", p1)
    assert not _anew(health.check_history(b, at(27.99)))          # one process so far
    # 1. the process is another one three minutes later; nobody pushed code: the note
    result(27.8, "j3", p2)
    note, = _anew(health.check_history(b, at(27.7)))
    assert "wa's process began anew 1 time(s) in the last 7 days" in note
    assert f"started {p2:%m-%d %H:%M} UTC" in note
    assert f"committed {at(28):%m-%d %H:%M} UTC, the first after {at(27.8):%m-%d %H:%M} UTC" in note
    assert "the branch cannot tell which" in note
    # 2. the planner pushes src/, the worker restarts for it: accounted for, still one
    _commit_at(b, at(26), "loop: a change of code", {"src/forecast/x.py": "x = 1\n"})
    result(25.8, "j4", p3)
    assert "1 time(s)" in _anew(health.check_history(b, at(25.7)))[0]
    # 3. a claim, six hours of nothing, a new process: the silence note's business, not this one's
    _commit_at(b, at(25.5), "loop: wa claims c1", {})
    result(19.8, "j5", p4)
    notes = health.check_history(b, at(19.7))
    assert any("went silent in the middle of a claim 1 time(s)" in n and "a NEW worker process came back" in n for n in notes)
    assert "1 time(s)" in _anew(notes)[0]
    # 4. pyproject.toml counts as code; a heartbeat from inside a job carries the same process
    _commit_at(b, at(19), "loop: a dependency", {"pyproject.toml": "[project]\nname = 'x'\n"})
    result(18.8, "j6", at(18.9))
    _commit_at(b, at(17.5), "loop: wa heartbeat (running j7)",
               {"loop/running/wa.json": json.dumps({"worker": "wa", "seen": _iso(at(17.5)), "state": "running",
                                                    "job": "j7", "started": _iso(at(18.9))})})
    assert "1 time(s)" in _anew(health.check_history(b, at(17.4)))[0]
    # 5. a second unexplained one, read from the heartbeat inside a job (the newer of the two files)
    _commit_at(b, at(16.5), "loop: wa heartbeat (running j8)",
               {"loop/running/wa.json": json.dumps({"worker": "wa", "seen": _iso(at(16.5)), "state": "running",
                                                    "job": "j8", "started": _iso(at(17.4))})})
    note, = _anew(health.check_history(b, at(16.4)))
    assert "2 time(s)" in note and f"started {at(17.4):%m-%d %H:%M} UTC" in note
    # heartbeats that are no heartbeat, or from code before `started`, say nothing and break nothing
    for k, text in enumerate(["not json", "[1, 2]", _hb(at(16), None), json.dumps({"seen": 5, "started": "soon"}),
                              json.dumps({"seen": _iso(at(15)), "started": "2026-12-05T10:00:00"})]):
        _commit_at(b, at(16 - k / 10), f"loop: wa k{k} ok tier=nano score=+0.0010", {"loop/workers/wa.json": text})
    assert "2 time(s)" in _anew(health.check_history(b, at(15)))[0]
    # a note, never a finding; and the other clone, once it has pulled, reads the same
    finds, notes = health.report(b, at(15))
    assert not any("began anew" in f for f in finds) and len(_anew(notes)) == 1
    assert health.heartbeat_history(a, "wa", at(40)) == []          # not pulled yet: nothing, no error
    assert health.heartbeat_history(b, "../wa", at(40)) == [] and health.heartbeat_history(b, None, at(40)) == []
    assert health.src_changes(b, at(40)) == [at(26), at(19)]
    assert health.heartbeat_history(tmp_path, "wa", at(40)) == [] and health.src_changes(tmp_path, at(40)) == []


def test_the_rule_on_hand_written_histories():
    def t(hour: int, minute: int = 0, day: int = 5) -> datetime:
        return datetime(2026, 12, day, hour, minute, tzinfo=UTC)

    # The real branch on 2026-12-05: started 09:13:19 in eight heartbeats up to 10:29, then 10:31:39 from 10:41 on;
    # the last change of src/ was at 00:22; the silence ran from 00:42 on the 4th to 09:13 on the 5th.
    beats = [(t(9, 15), t(9, 13)), (t(10, 29), t(9, 13)), (t(10, 41), t(10, 31)), (t(12, 6), t(10, 31))]
    silence = [(t(0, 42, day=4), t(9, 13))]
    rows = health.new_processes(beats, [t(0, 22)], silence)
    assert rows == [{"started": t(10, 31), "before": t(10, 29), "after": t(10, 41)}]
    # new code pushed while the process before was running accounts for it; pushed before that process began, or
    # after the new one began, it does not
    assert health.new_processes(beats, [t(9, 40)], silence) == []
    assert health.new_processes(beats, [t(10, 31)], silence) == []
    assert len(health.new_processes(beats, [t(9, 13)], silence)) == 1
    assert len(health.new_processes(beats, [t(10, 32)], silence)) == 1
    # a start inside a silence, or within five minutes of its end, is that silence's
    assert health.new_processes(beats, [], [(t(10, 29), t(10, 31))]) == []
    assert health.new_processes(beats, [], [(t(10, 0), t(10, 26))]) == []
    assert len(health.new_processes(beats, [], [(t(10, 0), t(10, 25))])) == 1
    # the first process known has none before it; one process is no restart; nothing is nothing
    assert health.new_processes(beats[:2], [], []) == [] and health.new_processes([], [], []) == []
    # a clock set back is not read as a start, and does not hide the next real one
    back = [(t(9), t(8)), (t(10), t(7)), (t(11), t(8)), (t(12), t(11, 30))]
    assert health.new_processes(back, [], []) == [{"started": t(11, 30), "before": t(11), "after": t(12)}]
    assert timedelta(minutes=5) == health.START_SLACK
