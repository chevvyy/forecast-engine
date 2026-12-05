"""The hour of day a worker's silences begin is stated, and "a pattern" is a rule fixed beforehand.

Backlog 'Model variants', item t. The log rows said of pc-5070ti's three silences "the same hour of
the evening", read by eye; the claims were at 21:07, 17:22 and 17:42 local time, so two were close
and one was not. ``health.common_hour`` turns the times silences began into local clock time and
calls it a pattern only if at least 3 begin inside one 2-hour window of the day and those are at
least two thirds of all. ``health.check_history`` writes it as a note over both kinds of silence
(after a claim, and between commits). A note only; it names no cause.
"""
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from test_loop import _setup
from test_started import _commit_at

from forecast.loop import health

DENVER = ZoneInfo("America/Denver")


def _hours(notes: list[str]) -> str:
    return next(n for n in notes if "began at these local times" in n)


def test_the_note_reads_dated_commits_of_both_kinds_on_a_real_remote(tmp_path):
    a, b = _setup(tmp_path)
    day = datetime.now(DENVER).replace(hour=0, minute=0, second=0, microsecond=0)

    def at(days_back: int, hour: int, minute: int = 0) -> datetime:
        d = (day - timedelta(days=days_back)).date()
        return datetime(d.year, d.month, d.day, hour, minute, tzinfo=DENVER).astimezone(UTC)

    # Three evenings: a claim at about half past five, its result five hours later (a silence in a claim).
    for k, (back, minute) in enumerate([(4, 30), (3, 40), (2, 50)], start=1):
        _commit_at(b, at(back, 17, minute), f"loop: wa claims c{k}", {})
        if k == 2:   # only two silences so far: too few for the note
            assert not any("began at these local times" in n for n in health.check_history(b, at(back, 18, 0)))
        _commit_at(b, at(back, 22, minute), f"loop: wa c{k} ok tier=nano score=+0.0010", {})
        if k < 3:    # idle and saying so every two hours until the next evening's claim: no silence between
            t = at(back, 22, minute) + timedelta(hours=2)
            while t < at(back - 1, 17, 0):
                _commit_at(b, t, "loop: wa heartbeat (idle)", {})
                t += timedelta(hours=2)
    # Then a silence that follows no claim: from the last result (22:50) to an idle heartbeat at 06:00.
    _commit_at(b, at(1, 6), "loop: wa heartbeat (idle)", {})
    notes = health.check_history(b, at(1, 6, 30))
    note = _hours(notes)
    assert "wa's 4 silences in the last 7 days began at these local times (America/Denver)" in note
    stamps = [f"{at(back, h, m).astimezone(DENVER):%m-%d %H:%M}" for back, h, m in [(4, 17, 30), (3, 17, 40), (2, 17, 50), (2, 22, 50)]]
    assert ", ".join(stamps) in note
    assert "a pattern: 3 of 4 began between 17:30 and 17:50" in note and "no common hour" not in note
    assert "names no cause" in note
    # it adds up the two other notes' counts and changes neither
    assert any("wa went silent in the middle of a claim 3 time(s)" in n for n in notes)
    assert any("wa was silent between commits 1 time(s)" in n for n in notes)

    # One more silence at another hour (06:00 to 11:00): 3 of 5 is under two thirds, the pattern is gone.
    _commit_at(b, at(1, 11), "loop: wa heartbeat (idle)", {})
    note = _hours(health.check_history(b, at(1, 11, 10)))
    assert "wa's 5 silences" in note and "a pattern" not in note.split("of all; ")[1]
    assert "no common hour: at most 3 of 5 began inside one window (17:30 to 17:50)" in note
    # a note, never a finding
    assert not any("local times" in f for f in health.report(b, at(1, 11, 10))[0])


def test_the_rule_on_hand_written_times():
    def utc(*a: int) -> datetime:
        return datetime(*a, tzinfo=UTC)

    # The real branch on 2026-12-04: claims at 04:07, 00:22 and 00:42 UTC are 21:07, 17:22, 17:42 in Denver.
    real = health.common_hour([utc(2026, 12, 2, 4, 7), utc(2026, 12, 3, 0, 22), utc(2026, 12, 4, 0, 42)])
    assert [f"{t:%m-%d %H:%M}" for t in real["local"]] == ["12-01 21:07", "12-02 17:22", "12-03 17:42"]
    assert (real["inside"], real["of"], real["from"], real["to"], real["pattern"]) == (2, 3, "17:22", "17:42", False)

    def local(day: int, hour: int, minute: int = 0, month: int = 12) -> datetime:
        return datetime(2026, month, day, hour, minute, tzinfo=DENVER)

    # fewer than three silences: nothing is said
    assert health.common_hour([local(1, 17), local(2, 17)]) is None
    assert health.common_hour([]) is None
    # three at one hour: a pattern; the window's ends count (exactly 120 minutes apart)
    c = health.common_hour([local(1, 17), local(2, 18), local(3, 19)])
    assert (c["inside"], c["from"], c["to"], c["pattern"]) == (3, "17:00", "19:00", True)
    assert health.common_hour([local(1, 17), local(2, 18), local(3, 19, 1)])["pattern"] is False
    # the day is a circle: half past eleven at night and twenty past one are one window
    c = health.common_hour([local(1, 23, 30), local(3, 0, 10), local(4, 1, 20)])
    assert (c["inside"], c["from"], c["to"], c["pattern"]) == (3, "23:30", "01:20", True)
    # two thirds of all: 4 of 6 is a pattern, 3 of 5 is not, 2 of 3 is not (fewer than 3 inside)
    evening = [local(d, 17, 5 * d) for d in (1, 2, 3, 4)]
    assert health.common_hour(evening + [local(5, 3), local(6, 9)])["pattern"] is True
    c = health.common_hour(evening[:3] + [local(5, 3), local(6, 9)])
    assert (c["inside"], c["of"], c["pattern"]) == (3, 5, False)
    # scattered: every window holds one
    c = health.common_hour([local(1, 2), local(2, 10), local(3, 18)])
    assert (c["inside"], c["pattern"]) == (1, False)
    # local clock time, not UTC: the same evening hour on both sides of the end of summer time (1 Nov 2026)
    c = health.common_hour([local(30, 17, 30, 10), local(31, 17, 30, 10), local(2, 17, 30, 11)])
    assert (c["inside"], c["from"], c["to"], c["pattern"]) == (3, "17:30", "17:30", True)
    # worker-written or odd values: a time without a zone is not read; an unknown zone gives no note
    assert health.common_hour([local(1, 17), local(2, 17), local(3, 17).replace(tzinfo=None), "17:00", None]) is None
    assert health.common_hour([local(1, 17), local(2, 17), local(3, 17)], zone="Not/A_Zone") is None
    assert health.common_hour([local(1, 17), local(2, 17), local(3, 17)], zone="../../etc/passwd") is None


def test_the_constants_are_the_rule_that_was_written_down():
    assert (health.LOCAL_ZONE, health.HOUR_MIN_SILENCES, health.HOUR_WINDOW_MINUTES, health.HOUR_SHARE) == (
        "America/Denver", 3, 120, (2, 3))
