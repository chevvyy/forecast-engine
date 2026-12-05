"""The planner's step-2 health checks as one read-only command (loop/PLANNER.md, 'Each cycle', step 2).

  python -m forecast.loop.health            # prints one line per finding, exits 1 if there is any

It reads ``loop/workers/``, ``loop/running/``, ``results/``, ``jobs/`` and ``configs/loop*.yaml`` and writes nothing. It
trains nothing, loads no bars and builds no rows (the holdout is not touched; there is no data here).
Everything it reads except the configs is worker-written data: a value of an unexpected type is
skipped or reported, never executed or trusted, and text from a result is cut and stripped before it
is printed.

A FINDING is something a cycle must act on or write down (exit code 1). A NOTE is context that needs
no action by itself (exit code 0 if there are only notes). What each check means, and what to do about
it, is in the runbook's step 2; this module only finds them.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from forecast.loop.jobfile import read_job
from forecast.loop.leaderboard import load_results
from forecast.utils.common import REPO, read_json

STALE_HOURS = 6.0          # a worker not seen for this long is down
BEAT_FRESH_HOURS = 2.0     # a heartbeat from inside a job (hourly, `worker.Beat`) this young means: alive in it
RUNNING_HOURS = 3.0        # a claim older than this is stuck (the longest tier budget is 1 hour)
OVERDUE_BUDGETS = 3.0      # a claim older than this many of its tier's `max_minutes` is overdue
HISTORY_DAYS = 7.0         # how far back claims that did not end in a timely result are counted
VAL_TOL = 1e-6             # folds[k].val, row-weighted, against pinball.* (float32 means of the same rows)
MEMBER_TOL = 2e-4          # an ensemble member scored again against its own record (float16 checkpoints)
SHOW = 5                   # examples printed per finding
# The hour of day a worker's silences begin (backlog 'Model variants', item t). All four fixed before
# the note was first read on real history; not to be moved after looking.
LOCAL_ZONE = "America/Denver"   # the zone the hours are stated in (the one Dev named)
HOUR_MIN_SILENCES = 3      # fewer silences than this in the history: no note
HOUR_WINDOW_MINUTES = 120  # one window of the day, in local clock time
HOUR_SHARE = (2, 3)        # "a pattern" = at least HOUR_MIN_SILENCES in one window AND this share of all

_PRINTABLE = re.compile(r"[^\x20-\x7e]")


def _text(v: object, n: int = 160) -> str:
    """Worker-written text made safe to print on one line."""
    return _PRINTABLE.sub(" ", str(v).splitlines()[0] if str(v) else "")[:n]


def _time(v: object) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(v))
    except ValueError:
        return None
    return t if t.tzinfo else None   # no naive datetimes: a time without a zone is not a time here


def _num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def tracks(repo: Path = REPO) -> dict[str, object]:
    """Config name -> its current ``eval.version`` (``loop`` = daily, ``loop_minute`` = minute)."""
    out = {}
    for p in sorted((repo / "configs").glob("loop*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and isinstance(cfg.get("eval"), dict) and "version" in cfg["eval"]:
            out[p.stem] = cfg["eval"]["version"]
    return out


def _current(results: list[dict], version: object) -> list[dict]:
    return [r for r in results if isinstance(r, dict) and r.get("eval_version", 1) == version]


def check_workers(repo: Path, now: datetime) -> tuple[list[str], list[str]]:
    finds, notes = [], []
    files = sorted((repo / "loop" / "workers").glob("*.json"))
    if not files:
        finds.append("workers: no heartbeat file in loop/workers/ (no worker has ever appeared)")
    for p in files:
        try:
            hb = read_json(p)
        except Exception:
            finds.append(f"workers: {p.name} is not readable JSON")
            continue
        seen = _time(hb.get("seen")) if isinstance(hb, dict) else None
        if seen is None:
            finds.append(f"workers: {p.stem} has no usable `seen` time")
            continue
        hours = (now - seen).total_seconds() / 3600
        state = hb.get("state") if hb.get("state") in ("failing", "idle") else None   # worker.pulse
        since = _time(hb.get("since")) or seen
        beat = running_beat(repo, p.stem)
        if beat and beat["seen"] <= seen:
            beat = None   # from a job that has ended since: the worker's own heartbeat is the newer word
        if hours > STALE_HOURS:
            was = f"; it was {state} then: {_text(hb.get('detail', ''), 120)}" if state else ""
            if beat is None and _num(hb.get("beat_minutes")) and hb["beat_minutes"] > 0:
                # Its code speaks from inside a job after that many minutes, and it has not.
                was += (f"; no heartbeat from inside a job since (it writes one after {hb['beat_minutes']:g} min "
                        f"in a job): the machine is off, asleep or offline")
            elif beat is None:
                was += ("; its last heartbeat is from code that writes none inside a job (before 2026-12-04): "
                        "off, asleep, offline or hung, the branch cannot tell which")
            elif (now - beat["seen"]).total_seconds() / 3600 <= BEAT_FRESH_HOURS:
                was += (f"; but it is ALIVE inside job {beat['job']}: heartbeat from inside it "
                        f"{(now - beat['seen']).total_seconds() / 60:.0f} min ago, {beat['minutes']} min into "
                        f"the job (a job that hangs or runs far past its budget, not a machine that is off)")
            else:
                was += (f"; its last word came from inside job {beat['job']} at {beat['seen'].isoformat()}, "
                        f"{beat['minutes']} min into it, and nothing since: the machine stopped after that")
            finds.append(f"workers: {p.stem} last seen {hours:.1f} h ago ({seen.isoformat()}), limit {STALE_HOURS:g} h{was}")
        elif beat and (now - beat["seen"]).total_seconds() / 3600 <= BEAT_FRESH_HOURS:
            notes.append(f"workers: {p.stem} is inside job {beat['job']}, {beat['minutes']} min into it (heartbeat "
                         f"from inside the job {(now - beat['seen']).total_seconds() / 60:.0f} min ago): longer than "
                         f"any tier's budget; see the claim in jobs/running/")
        elif state == "failing":
            finds.append(f"workers: {p.stem} is alive but failing since {since.isoformat()} "
                         f"({(now - since).total_seconds() / 3600:.1f} h, no job runs): {_text(hb.get('detail', ''), 120)}")
        elif state == "idle":
            notes.append(f"workers: {p.stem} is alive and idle since {since.isoformat()} "
                         f"({_text(hb.get('detail', ''), 120)}): not a fault")
        elif hb.get("shared"):
            notes.append(f"workers: {p.stem} reports a shared GPU ({_text(hb['shared'], 80)}): nano jobs only, not a fault")
    return finds, notes


def check_failures(results: list[dict], track: str, version: object) -> tuple[list[str], list[str]]:
    """Failed results of the current version, grouped by the first line of their error."""
    finds, notes = [], []
    groups: Counter = Counter()
    example: dict[str, str] = {}
    for r in _current(results, version):
        if r.get("status") != "error":
            continue
        job = r.get("job") if isinstance(r.get("job"), dict) else {}
        err = _text(r.get("error", "no error text"))
        if job.get("quantize") and "TimeoutError" in err:
            notes.append(f"{track} {version}: quantize job {_text(r.get('id'), 80)} ran out of time (a finding about speed, not a fault)")
            continue
        groups[err] += 1
        example.setdefault(err, _text(r.get("id"), 80))
    for err, n in groups.most_common(SHOW):
        finds.append(f"{track} {version}: {n} failed result(s), e.g. {example[err]}: {err}")
    if len(groups) > SHOW:
        finds.append(f"{track} {version}: and {len(groups) - SHOW} more kinds of failure")
    return finds, notes


def check_same_basis(results: list[dict], track: str, version: object) -> list[str]:
    """One ``data_hash``, one symbol count and one LightGBM loss pair among the finished runs of a
    version: scores of runs that differ in one of them are not comparable with each other."""
    ok = [r for r in _current(results, version) if r.get("status") == "ok"]
    finds = []

    def split(name: str, value) -> None:
        seen: dict[str, list[dict]] = {}
        for r in ok:
            v = value(r)
            if v is not None:
                seen.setdefault(_text(v, 60), []).append(r)
        if len(seen) > 1:
            parts = "; ".join(f"{k}: {len(v)} run(s) by {', '.join(sorted({_text(r.get('worker'), 30) for r in v}))}"
                              for k, v in sorted(seen.items(), key=lambda kv: -len(kv[1])))
            finds.append(f"{track} {version}: {len(seen)} different {name} among finished runs, do not compare them ({parts})")

    def pair(r: dict):
        p = r.get("pinball") if isinstance(r.get("pinball"), dict) else {}
        if not (_num(p.get("ret_gbdt")) and _num(p.get("vol_gbdt"))):
            return None
        return f"{p['ret_gbdt']:.5f} / {p['vol_gbdt']:.5f}"

    split("data_hash values", lambda r: r.get("data_hash"))
    split("symbol counts", lambda r: r.get("symbols"))
    split("LightGBM loss pairs", pair)
    return finds


def check_fold_sums(results: list[dict], track: str, version: object) -> list[str]:
    """``folds[k].val``, weighted by ``n_val``, must give back ``pinball.*_model`` / ``*_baseline``."""
    bad = []
    for r in _current(results, version):
        folds, pin = r.get("folds"), r.get("pinball")
        if r.get("status") not in ("ok", "measured") or not isinstance(folds, list) or not isinstance(pin, dict):
            continue
        if not folds or not all(isinstance(f, dict) and isinstance(f.get("val"), dict) and _num(f.get("n_val"))
                                and f["n_val"] > 0 for f in folds):
            continue   # results from before 2026-12-01 13:10 have no `val`: not a fault
        rows = sum(f["n_val"] for f in folds)
        for k in ("ret_model", "ret_baseline", "vol_model", "vol_baseline"):
            if not _num(pin.get(k)) or not all(_num(f["val"].get(k)) for f in folds):
                continue
            mean = sum(f["val"][k] * f["n_val"] for f in folds) / rows
            if abs(mean - pin[k]) > VAL_TOL:
                bad.append(f"{_text(r.get('id'), 80)} {k} {mean:.7f} against {pin[k]:.7f}")
                break
    if not bad:
        return []
    return [f"{track} {version}: {len(bad)} result(s) whose per-fold validation losses do not add up to "
            f"`pinball` (e.g. {'; '.join(bad[:SHOW])})"]


def check_ensembles(results: list[dict], track: str, version: object) -> list[str]:
    """A member scored again inside an ensemble must agree with what its own run recorded."""
    bad = []
    for r in _current(results, version):
        ens = r.get("ensemble")
        if r.get("status") != "measured" or not isinstance(ens, dict) or not isinstance(ens.get("members"), list):
            continue
        for m in ens["members"]:
            if not isinstance(m, dict) or not (_num(m.get("score")) and _num(m.get("recorded_score"))):
                continue
            if abs(m["score"] - m["recorded_score"]) > MEMBER_TOL:
                bad.append(f"{_text(m.get('id'), 80)} in {_text(r.get('id'), 80)}: {m['score']:+.4f} against "
                           f"its record {m['recorded_score']:+.4f}")
    if not bad:
        return []
    return [f"{track} {version}: {len(bad)} ensemble member(s) do not reproduce their recorded score, the "
            f"folder is not that run (e.g. {'; '.join(bad[:SHOW])})"]


def _jobs(folder: Path) -> list[tuple[Path, dict]]:
    out = []
    for p in sorted(folder.glob("*.yaml")):
        try:
            job = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            job = None
        out.append((p, job if isinstance(job, dict) else {}))
    return out


def claimed_at(path: Path, repo: Path) -> datetime:
    """When a file in ``jobs/running/`` got there: its last commit, or (outside git) its mtime. A fresh
    clone sets every mtime to the time of the clone, so the commit is asked first."""
    try:
        r = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(path.relative_to(repo))], cwd=repo,
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            return datetime.fromtimestamp(int(r.stdout.strip()), UTC)
    except (OSError, subprocess.SubprocessError):
        pass
    return datetime.fromtimestamp(path.stat().st_mtime, UTC)


def budgets(repo: Path = REPO) -> dict[str, dict[str, float]]:
    """Config name -> tier -> ``max_minutes`` (the wall-clock budget a job of that tier may use)."""
    out: dict[str, dict[str, float]] = {}
    for p in sorted((repo / "configs").glob("loop*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        tiers = cfg.get("tiers") if isinstance(cfg, dict) else None
        if isinstance(tiers, dict):
            out[p.stem] = {str(t): float(v["max_minutes"]) for t, v in tiers.items()
                           if isinstance(v, dict) and _num(v.get("max_minutes")) and v["max_minutes"] > 0}
    return out


def tier_names(repo: Path = REPO) -> dict[str, set[str]]:
    """Config name -> the tiers a job of that config can name (what ``worker.runnable`` asks of one:
    a mapping with ``min_vram_gb`` and ``max_minutes``). A config that cannot be read, or has no
    ``tiers`` mapping at all, is left out: nothing is said about its jobs' tiers."""
    out: dict[str, set[str]] = {}
    for p in sorted((repo / "configs").glob("loop*.yaml")):
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError):
            continue
        tiers = cfg.get("tiers") if isinstance(cfg, dict) else None
        if isinstance(tiers, dict):
            out[p.stem] = {str(t) for t, v in tiers.items()
                           if isinstance(v, dict) and "min_vram_gb" in v and "max_minutes" in v}
    return out


def budget_minutes(job: dict, table: dict[str, dict[str, float]]) -> float | None:
    """The minutes a job may take: its own ``max_minutes`` if it names one, else its tier's. None if
    neither is a usable number (the job file is worker-written once it is claimed)."""
    own = job.get("max_minutes")
    if _num(own) and own > 0:
        return float(own)
    track, tier = job.get("config") or "loop", job.get("tier")
    if not isinstance(track, str) or not isinstance(tier, str):
        return None
    return table.get(track, {}).get(tier)


def running_beat(repo: Path, worker: object) -> dict | None:
    """The worker's heartbeat from INSIDE a job (``loop/running/<worker>.json``, ``worker.Beat``: first
    after an hour in one job, then hourly), or None. Worker-written: only a zoned ``seen``, a plain job
    id and a whole number of minutes are taken from it. The file is never deleted, so it speaks of the
    present only while its ``seen`` is newer than the worker's own heartbeat; the callers check that."""
    if not isinstance(worker, str) or not _NAME.fullmatch(worker):
        return None
    try:
        hb = read_json(repo / "loop" / "running" / f"{worker}.json")
    except Exception:
        return None
    if not isinstance(hb, dict) or hb.get("state") != "running":
        return None
    seen, job, minutes = _time(hb.get("seen")), hb.get("job"), hb.get("minutes")
    if seen is None or not isinstance(job, str) or not _JOB_ID.fullmatch(job):
        return None
    if isinstance(minutes, bool) or not isinstance(minutes, int) or not 0 <= minutes < 10**6:
        return None
    return {"seen": seen, "job": job, "minutes": minutes}


def _heartbeat(repo: Path, worker: object) -> datetime | None:
    if not isinstance(worker, str) or not _NAME.fullmatch(worker):
        return None
    try:
        hb = read_json(repo / "loop" / "workers" / f"{worker}.json")
    except Exception:
        return None
    return _time(hb.get("seen")) if isinstance(hb, dict) else None


def check_running(repo: Path, results: list[dict], now: datetime, claimed=claimed_at) -> list[str]:
    finds = []
    by_id = {r.get("id") for r in results if isinstance(r, dict) and isinstance(r.get("id"), str)}
    table = budgets(repo)
    for p, job in _jobs(repo / "jobs" / "running"):
        _, fault = read_job(p)
        if fault:
            # `worker.recover` skips it, so the worker that wrote it never hands it back or closes it.
            finds.append(f"running: {_text(p.name, 80)} cannot be read as a job ({fault}): no worker recovers "
                         f"it; delete it")
            continue
        jid, worker = job.get("id", p.stem), job.get("worker")
        since = claimed(p, repo)
        hours = (now - since).total_seconds() / 3600
        what = "delete it (worker-invented)" if job.get("origin") == "worker" else "move it back to queued/"
        if jid in by_id:
            finds.append(f"running: {p.name} already has a result: {what.replace('move it back to queued/', 'move it to done/')}")
        elif hours > RUNNING_HOURS:
            inside = running_beat(repo, worker)
            alive = ""
            if (inside and inside["job"] == jid and inside["seen"] > since
                    and (now - inside["seen"]).total_seconds() / 3600 <= BEAT_FRESH_HOURS):
                alive = (f"; the worker is still ALIVE inside it (heartbeat from inside this job "
                         f"{(now - inside['seen']).total_seconds() / 60:.0f} min ago): moving the claim does not free "
                         f"the machine, only restarting the worker there does")
            finds.append(f"running: {p.name} claimed {hours:.1f} h ago by {_text(worker, 30)}, limit {RUNNING_HOURS:g} h: {what}{alive}")
        else:
            newer = [r for r in results if isinstance(r, dict) and worker and r.get("worker") == worker
                     and (_time(r.get("finished")) or since) > since + timedelta(seconds=60)]
            budget = budget_minutes(job, table)
            if newer:
                finds.append(f"running: {p.name} was claimed by {_text(worker, 30)}, which has finished "
                             f"{len(newer)} other job(s) since: {what}")
            elif budget and hours * 60 > OVERDUE_BUDGETS * budget:
                # A worker writes its heartbeat between jobs only, so from the branch a machine that is
                # off or asleep and a job that hangs look the same. Say that, and no more than that.
                seen = _heartbeat(repo, worker)
                if seen and seen > since + timedelta(seconds=60):
                    beat = (f"its heartbeat is newer ({seen.isoformat()}), so the worker is alive and "
                            f"is not running this job")
                else:
                    beat = "no heartbeat since: the machine stopped or the job hangs (the branch cannot tell which)"
                    inside = running_beat(repo, worker)
                    if inside and inside["job"] == jid and inside["seen"] > since:
                        age = (now - inside["seen"]).total_seconds() / 3600
                        if age <= BEAT_FRESH_HOURS:
                            beat = (f"but the worker is ALIVE inside it (heartbeat from inside this job "
                                    f"{age * 60:.0f} min ago, {inside['minutes']} min into it): the job hangs or "
                                    f"runs far past its budget")
                        else:
                            beat = (f"its last heartbeat from inside this job was at {inside['seen'].isoformat()} "
                                    f"({inside['minutes']} min into it), nothing since: the machine stopped after that")
                finds.append(f"running: {p.name} claimed {hours:.1f} h ago by {_text(worker, 30)}, over "
                             f"{OVERDUE_BUDGETS:g} times its budget of {budget:g} min, {beat}; nothing to move "
                             f"before {RUNNING_HOURS:g} h")
    return finds


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")
_CLAIM = re.compile(r"loop: ([A-Za-z0-9][A-Za-z0-9_.-]{0,39}) claims ([A-Za-z0-9][A-Za-z0-9_.-]{0,119})")
_OTHER = re.compile(r"loop: ([A-Za-z0-9][A-Za-z0-9_.-]{0,39}) (\S+)")


def git_history(repo: Path, since: datetime) -> tuple[list[tuple[datetime, str]], datetime | None]:
    """(commit time, subject) of the branch's commits after ``since``, in history order (oldest first), and, if the clone
    is shallow, the time its history starts (None = the history is complete). Read-only. Empty outside
    a git checkout whose top folder is ``repo`` (a test folder inside another repository is not one)."""
    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    try:
        if top is None or not Path(top.strip()).samefile(repo):
            return [], None
    except OSError:
        return [], None
    out = git("log", "--reverse", f"--since={int(since.timestamp())}", "--format=%ct%x09%s") or ""
    commits = []
    for line in out.splitlines():
        t, _, subject = line.partition("\t")
        if t.isdigit():
            commits.append((datetime.fromtimestamp(int(t), UTC), subject))
    starts = None
    if (git("rev-parse", "--is-shallow-repository") or "").strip() == "true":
        first = (git("log", "--reverse", "--format=%ct") or "").split()
        starts = datetime.fromtimestamp(int(first[0]), UTC) if first and first[0].isdigit() else None
    return commits, starts


def _job_of(repo: Path, jid: str) -> dict:
    for folder in ("done", "running", "queued"):
        p = repo / "jobs" / folder / f"{jid}.yaml"
        if p.is_file():
            try:
                job = yaml.safe_load(p.read_text(encoding="utf-8"))
            except Exception:
                job = None
            if isinstance(job, dict):
                return job
    return {}


def broken_claims(commits: list[tuple[datetime, str]], now: datetime, limit_minutes) -> list[dict]:
    """Claims that did not end in a timely result, from the workers' own commit subjects.

    A worker commits ``loop: <name> claims <id>``, runs the job, and commits ``loop: <name> <id>
    <status>``. A claim is BROKEN if that worker's next commit is not this job's result (it claimed
    again, recovered or sent a heartbeat: the job was interrupted), or if the next commit, or ``now``
    when there is none, is more than ``limit_minutes(id)`` after the claim (the machine was off or
    asleep, or the job hung). Subjects are worker-written text: they are matched against two fixed
    patterns and nothing else is done with them. One entry per broken claim: worker, id, claimed,
    hours until the worker's next commit (or until now), whether that commit was the job's result
    (`finished`) and whether there was none at all (`open`)."""
    claimers = {m.group(1) for _, subject in commits if (m := _CLAIM.fullmatch(subject))}
    by_worker: dict[str, list[tuple[datetime, str, str]]] = {w: [] for w in claimers}
    for t, subject in commits:                 # in the order given: commits of one second keep theirs
        m = _CLAIM.fullmatch(subject)
        if m:
            by_worker[m.group(1)].append((t, "claim", m.group(2)))
            continue
        m = _OTHER.match(subject)              # other commits count only for a name that has claimed
        if m and m.group(1) in claimers:
            by_worker[m.group(1)].append((t, "other", m.group(2)))
    out = []
    for worker, events in by_worker.items():
        events.sort(key=lambda e: e[0])
        for k, (t, kind, jid) in enumerate(events):
            if kind != "claim":
                continue
            nxt = events[k + 1] if k + 1 < len(events) else None
            gap = ((nxt[0] if nxt else now) - t).total_seconds() / 60
            finished = bool(nxt and nxt[1] == "other" and nxt[2] == jid)
            if (nxt and not finished) or gap > limit_minutes(jid):
                out.append({"worker": worker, "id": jid, "claimed": t, "hours": gap / 60,
                            "finished": finished, "open": nxt is None})
    return sorted(out, key=lambda b: b["claimed"])


def started_after(repo: Path, worker: object, after: datetime) -> datetime | None:
    """``started`` (when the worker's process began, ``worker.STARTED``) of the first heartbeat that
    ``worker`` committed at or after ``after``: its ``loop/workers/<name>.json`` or
    ``loop/running/<name>.json`` as that commit has it, whichever carries the newer ``seen``. None if
    there is no such commit in this clone, the folder is no checkout, or the heartbeat has no zoned
    ``started`` (written by code from before 2026-12-04 09:10, or not a heartbeat). Read-only; the
    file is worker-written data: one time is parsed from it and nothing else is used."""
    if not isinstance(worker, str) or not _NAME.fullmatch(worker):
        return None

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    try:
        if top is None or not Path(top.strip()).samefile(repo):
            return None
    except OSError:
        return None
    paths = [f"loop/workers/{worker}.json", f"loop/running/{worker}.json"]
    out = git("log", "--reverse", f"--since={int(after.timestamp()) - 1}", "--format=%ct%x09%H", "--", *paths) or ""
    for line in out.splitlines():
        t, _, commit = line.partition("\t")
        if not t.isdigit() or datetime.fromtimestamp(int(t), UTC) < after or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            continue
        best: tuple[datetime, datetime | None] | None = None
        for path in paths:
            try:
                hb = json.loads(git("show", f"{commit}:{path}") or "")
            except ValueError:
                continue
            seen = _time(hb.get("seen")) if isinstance(hb, dict) else None
            if seen is not None and (best is None or seen > best[0]):
                best = (seen, _time(hb.get("started")))
        return best[1] if best else None
    return None


def _git_read(repo: Path, *args: str, data: bytes | None = None) -> bytes | None:
    """Output of one read-only git command in ``repo``; None if it fails or ``repo`` is not the top
    folder of a checkout (a test folder inside another repository is not one)."""
    def run(*a: str, stdin: bytes | None = None) -> bytes | None:
        try:
            r = subprocess.run(["git", *a], cwd=repo, capture_output=True, input=stdin, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    top = run("rev-parse", "--show-toplevel")
    try:
        if top is None or not Path(top.decode("utf-8", "replace").strip()).samefile(repo):
            return None
    except OSError:
        return None
    return run(*args, stdin=data)


def heartbeat_history(repo: Path, worker: object, since: datetime) -> list[tuple[datetime, datetime]]:
    """(commit time, ``started``) of every heartbeat ``worker`` committed after ``since``, oldest first:
    its ``loop/workers/<name>.json`` or ``loop/running/<name>.json`` as each commit that touched one
    has it, whichever carries the newer ``seen`` (as ``started_after`` reads one). Commits whose
    heartbeat has no zoned ``started`` are left out. Two git calls whatever the number of commits
    (``cat-file --batch``). Read-only; worker-written data: one time per file is parsed, nothing else."""
    if not isinstance(worker, str) or not _NAME.fullmatch(worker):
        return []
    paths = [f"loop/workers/{worker}.json", f"loop/running/{worker}.json"]
    log = _git_read(repo, "log", "--reverse", f"--since={int(since.timestamp())}", "--format=%ct%x09%H", "--", *paths)
    commits = []
    for line in (log or b"").decode("ascii", "replace").splitlines():
        t, _, commit = line.partition("\t")
        if t.isdigit() and re.fullmatch(r"[0-9a-f]{40,64}", commit):
            commits.append((datetime.fromtimestamp(int(t), UTC), commit))
    if not commits:
        return []
    ask = "".join(f"{c}:{path}\n" for _, c in commits for path in paths).encode("ascii")
    raw = _git_read(repo, "cat-file", "--batch", data=ask)
    if raw is None:
        return []
    blobs, pos = [], 0
    for _ in range(len(commits) * len(paths)):   # one answer per line asked, in order
        end = raw.find(b"\n", pos)
        if end < 0:
            return []
        head = raw[pos:end].split()
        pos = end + 1
        if len(head) == 3 and head[1] == b"blob" and head[2].isdigit():
            size = int(head[2])
            blobs.append(raw[pos:pos + size])
            pos += size + 1
        else:
            blobs.append(None)                   # "<name> missing": that commit has no such file
    out = []
    for k, (t, _) in enumerate(commits):
        best: tuple[datetime, datetime | None] | None = None
        for blob in blobs[k * len(paths):(k + 1) * len(paths)]:
            try:
                hb = json.loads(blob) if blob is not None else None
            except ValueError:
                continue
            seen = _time(hb.get("seen")) if isinstance(hb, dict) else None
            if seen is not None and (best is None or seen > best[0]):
                best = (seen, _time(hb.get("started")))
        if best and best[1] is not None:
            out.append((t, best[1]))
    return out


def src_changes(repo: Path, since: datetime) -> list[datetime]:
    """Commit times after ``since`` of the commits that changed what a worker restarts for
    (``src/`` or ``pyproject.toml``: ``worker.Git.src_rev``), oldest first. Read-only."""
    log = _git_read(repo, "log", "--reverse", f"--since={int(since.timestamp())}", "--format=%ct", "--", "src", "pyproject.toml")
    return [datetime.fromtimestamp(int(t), UTC) for t in (log or b"").decode("ascii", "replace").split() if t.isdigit()]


START_SLACK = timedelta(minutes=5)   # a process that begins this long after a silence ended still belongs to it


def new_processes(beats: list[tuple[datetime, datetime]], changes: list[datetime],
                  silences: list[tuple[datetime, datetime]]) -> list[dict]:
    """Process starts of one worker that nothing on the branch accounts for.

    ``beats`` is ``heartbeat_history`` (commit time, ``started``). Where ``started`` moves forward from
    one heartbeat to the next, a new process began. That is accounted for if a commit in ``changes``
    lies after the start of the process before and not after the new start (the worker restarts
    itself for new code), or if the new start lies inside one of ``silences`` (begin, end; up to
    ``START_SLACK`` after its end): the silence notes speak of that one. The first ``started`` in
    ``beats`` has no process before it and is never listed; a ``started`` that moves BACK is a clock
    set wrong and is not read. One entry per start left over: ``started``, ``before`` (the last
    heartbeat commit of the process before) and ``after`` (the new one's first)."""
    out: list[dict] = []
    prev: datetime | None = None
    last: datetime | None = None
    for t, started in beats:
        if prev is not None and started > prev:
            by_code = any(prev < c <= started for c in changes)
            by_silence = any(a <= started <= b + START_SLACK for a, b in silences)
            if not by_code and not by_silence:
                out.append({"started": started, "before": last, "after": t})
        if prev is None or started >= prev:
            prev, last = started, t
    return out


def lived_through(b: dict, started: datetime | None, mark: str = "the claim") -> str:
    """What the first heartbeat after a silence says of it, as a clause for the note ("" = nothing).
    ``b`` is an entry of ``broken_claims`` or of ``quiet_gaps`` (there ``claimed`` is the time of the
    worker's last commit before the silence, and ``mark`` names it). A process that began before that
    commit and still spoke after the silence lived through it; one that began after it did not exist
    when it was made."""
    if started is None or b["open"]:
        return ""
    if started <= b["claimed"]:
        return (f"; the worker process LIVED through it (started {started:%m-%d %H:%M} UTC, before {mark}: "
                f"the machine was suspended and resumed, or the job hung and came loose)")
    if started > b["claimed"] + timedelta(hours=b["hours"]) + timedelta(minutes=5):
        return ""   # that process began after the worker was already back: it says nothing of this silence
    return (f"; a NEW worker process came back (started {started:%m-%d %H:%M} UTC, after {mark}: a crash, "
            f"a reboot or the bootstrap run again)")


def worker_names(repo: Path) -> set[str]:
    """Names with a heartbeat file in ``loop/workers/`` (plain names only; the folder is worker-written)."""
    return {p.stem for p in (repo / "loop" / "workers").glob("*.json") if _NAME.fullmatch(p.stem)}


def quiet_gaps(commits: list[tuple[datetime, str]], now: datetime, limit_minutes: float,
               names: set[str] = frozenset()) -> list[dict]:
    """Silences that follow NO claim, from the workers' own commit subjects.

    ``broken_claims`` starts from claim commits only. A worker-invented job of a tier whose budget is
    ``worker.QUIET_CLAIM_MINUTES`` or less has no claim on the branch, and between jobs there is none
    either, so a machine that stops there leaves no broken claim. Here: every gap longer than
    ``limit_minutes`` between two consecutive commits of one worker (or between its last commit and
    ``now``) whose EARLIER commit is not a claim. A gap after a claim is ``broken_claims``'s row and is
    left to it, so no silence is counted twice. A worker is a name that has claimed in ``commits`` or
    one of ``names`` (the heartbeat files); other subjects that begin "loop: <word>" are the planner's.
    Subjects are worker-written text: matched against two fixed patterns, nothing else is done with
    them. One entry per gap, shaped like ``broken_claims``'s: worker, ``claimed`` (the time of the
    commit before the gap), hours, ``open`` (no commit since)."""
    workers = {m.group(1) for _, subject in commits if (m := _CLAIM.fullmatch(subject))}
    workers |= {n for n in names if isinstance(n, str) and _NAME.fullmatch(n)}
    by_worker: dict[str, list[tuple[datetime, bool]]] = {w: [] for w in workers}
    for t, subject in commits:
        m = _CLAIM.fullmatch(subject)
        if m:
            by_worker[m.group(1)].append((t, True))
            continue
        m = _OTHER.match(subject)
        if m and m.group(1) in workers:
            by_worker[m.group(1)].append((t, False))
    out = []
    for worker, events in by_worker.items():
        events.sort(key=lambda e: e[0])           # stable: commits of one second keep their order
        for k, (t, is_claim) in enumerate(events):
            if is_claim:
                continue
            nxt = events[k + 1][0] if k + 1 < len(events) else None
            gap = ((nxt or now) - t).total_seconds() / 60
            if gap > limit_minutes:
                out.append({"worker": worker, "claimed": t, "hours": gap / 60, "open": nxt is None})
    return sorted(out, key=lambda b: b["claimed"])


def common_hour(begins: list[datetime], zone: str = LOCAL_ZONE) -> dict | None:
    """Do the times in ``begins`` (zoned; when silences began) share an hour of the day?

    Each is turned into local clock time in ``zone``; the busiest window of ``HOUR_WINDOW_MINUTES``
    of the day is found (the day is a circle: 23:30 and 00:30 are an hour apart; both ends count).
    The rule, written before it was read on real history: "a pattern" only if at least
    ``HOUR_MIN_SILENCES`` begin inside one window and they are at least ``HOUR_SHARE`` of all.
    None with fewer than ``HOUR_MIN_SILENCES`` times, or when the zone database is missing. It counts
    clock times and names no cause. Returns the local times in order, the count inside the busiest
    window (the earliest such window of the day on a tie), that window's first and last clock time
    and the verdict."""
    try:
        tz = ZoneInfo(zone)
    except Exception:
        return None
    local = sorted(t.astimezone(tz) for t in begins if isinstance(t, datetime) and t.tzinfo is not None)
    if len(local) < HOUR_MIN_SILENCES:
        return None
    minutes = sorted(t.hour * 60 + t.minute for t in local)
    best, first, last = 0, 0, 0
    for m in minutes:
        inside = [(x - m) % 1440 for x in minutes if (x - m) % 1440 <= HOUR_WINDOW_MINUTES]
        if len(inside) > best:
            best, first, last = len(inside), m, (m + max(inside)) % 1440
    num, den = HOUR_SHARE
    return {"local": local, "inside": best, "of": len(local), "from": f"{first // 60:02d}:{first % 60:02d}",
            "to": f"{last // 60:02d}:{last % 60:02d}",
            "pattern": best >= HOUR_MIN_SILENCES and best * den >= num * len(local)}


def check_history(repo: Path, now: datetime, history=git_history, started=started_after,
                  beats=heartbeat_history, changes=src_changes) -> list[str]:
    """Notes, never findings: how often each worker went silent in the middle of a claim (its next
    commit came later than ``OVERDUE_BUDGETS`` budgets of the job) in the last ``HISTORY_DAYS`` days,
    and how often it dropped a claim and was back sooner. A count of what the branch shows, not a
    diagnosis; a claim that is open and overdue now is also a finding of ``check_running``.
    Of each silence that ended, the note also says whether the worker's process lived through it
    (``lived_through``, from ``started`` in the first heartbeat after it), when that heartbeat has one.
    A third note counts the silences that follow no claim (``quiet_gaps``), read the same way.
    A fourth, for a worker with ``HOUR_MIN_SILENCES`` or more silences of both kinds together, states
    the local hour each began and whether they share one by a rule fixed beforehand (``common_hour``).
    A fifth lists the times a worker's process began anew with neither new code on the branch nor one
    of those silences to account for it (``new_processes``): a restart between two commits a few
    minutes apart, which no other note can see."""
    since = now - timedelta(days=HISTORY_DAYS)
    commits, starts = history(repo, since)
    if not commits:
        return []
    table = budgets(repo)
    longest = max((m for tiers in table.values() for m in tiers.values()), default=RUNNING_HOURS * 60 / OVERDUE_BUDGETS)

    def limit(jid: str) -> float:
        return OVERDUE_BUDGETS * (budget_minutes(_job_of(repo, jid), table) or longest)

    notes = []
    span = f"the last {HISTORY_DAYS:g} days"
    if starts and starts > since + timedelta(hours=1):
        span = f"the {(now - starts).total_seconds() / 3600:.1f} h of history in this shallow clone"
        notes.append(f"history: this clone's commits start {starts.isoformat()}; `git fetch --shallow-since` "
                     f"{HISTORY_DAYS:g} days back before reading the count below as a week's")
    per: dict[str, list[dict]] = {}
    for b in broken_claims(commits, now, limit):
        b["silent"] = b["hours"] * 60 > limit(b["id"])
        per.setdefault(b["worker"], []).append(b)
    for worker, rows in sorted(per.items()):
        def one(b: dict) -> str:
            end = "still open" if b["open"] else "its result came late" if b["finished"] else "no result followed"
            text = f"{b['id']} claimed {b['claimed']:%m-%d %H:%M} UTC, next commit {b['hours']:.1f} h later, {end}"
            if b["silent"] and not b["open"]:
                text += lived_through(b, started(repo, b["worker"], b["claimed"] + timedelta(hours=b["hours"])))
            return text
        silent = [b for b in rows if b["silent"]]
        if silent:
            notes.append(f"workers: {worker} went silent in the middle of a claim {len(silent)} time(s) in {span} "
                         f"(longer than {OVERDUE_BUDGETS:g} times the job's budget; off, asleep or hung: the branch "
                         f"cannot tell which, unless said below); latest: {'; '.join(one(b) for b in silent[-SHOW:])}")
        if len(rows) > len(silent):
            notes.append(f"workers: {worker} dropped {len(rows) - len(silent)} claim(s) and was back within the "
                         f"limit in {span} (a restart or a crash that recovered)")
    # Silences that follow no claim (a quiet worker-invented job, or between jobs): `broken_claims`
    # cannot see them, so the count above alone would be too low.
    gaps: dict[str, list[dict]] = {}
    for g in quiet_gaps(commits, now, OVERDUE_BUDGETS * longest, worker_names(repo)):
        gaps.setdefault(g["worker"], []).append(g)
    for worker, rows in sorted(gaps.items()):
        def gap(g: dict) -> str:
            if g["open"]:
                return f"last commit {g['claimed']:%m-%d %H:%M} UTC, nothing for {g['hours']:.1f} h, still open"
            text = f"last commit {g['claimed']:%m-%d %H:%M} UTC, next commit {g['hours']:.1f} h later"
            return text + lived_through(g, started(repo, g["worker"], g["claimed"] + timedelta(hours=g["hours"])),
                                        "that commit")
        notes.append(f"workers: {worker} was silent between commits {len(rows)} time(s) in {span} (no claim on the "
                     f"branch: a quiet job or idle; longer than {OVERDUE_BUDGETS:g} times the longest budget of "
                     f"{longest:g} min; not counted among the silences in the middle of a claim); latest: "
                     f"{'; '.join(gap(g) for g in rows[-SHOW:])}")
    # The hour of day the silences began, both kinds together, by a rule fixed beforehand.
    begins: dict[str, list[datetime]] = {}
    for worker, rows in per.items():
        begins.setdefault(worker, []).extend(b["claimed"] for b in rows if b["silent"])
    for worker, rows in gaps.items():
        begins.setdefault(worker, []).extend(g["claimed"] for g in rows)
    num, den = HOUR_SHARE
    for worker, times in sorted(begins.items()):
        c = common_hour(times)
        if c is None:
            continue
        verdict = (f"a pattern: {c['inside']} of {c['of']} began between {c['from']} and {c['to']}" if c["pattern"]
                   else f"no common hour: at most {c['inside']} of {c['of']} began inside one window"
                        + (f" ({c['from']} to {c['to']})" if c["inside"] > 1 else ""))
        notes.append(f"workers: {worker}'s {c['of']} silences in {span} began at these local times ({LOCAL_ZONE}): "
                     f"{', '.join(f'{t:%m-%d %H:%M}' for t in c['local'][-2 * SHOW:])}; rule fixed beforehand: a "
                     f"pattern only if at least {HOUR_MIN_SILENCES} begin inside one {HOUR_WINDOW_MINUTES}-minute "
                     f"window of the day and they are at least {num}/{den} of all; {verdict}. It counts clock "
                     f"times of the last commit before each silence and names no cause")
    # Process starts that neither new code nor one of the silences above accounts for.
    for worker in sorted(set(per) | set(gaps) | worker_names(repo)):
        silences = [(b["claimed"], now if b["open"] else b["claimed"] + timedelta(hours=b["hours"]))
                    for b in [x for x in per.get(worker, []) if x["silent"]] + gaps.get(worker, [])]
        rows = new_processes(beats(repo, worker, since), changes(repo, since), silences)
        if rows:
            notes.append(f"workers: {worker}'s process began anew {len(rows)} time(s) in {span} with no change of "
                         f"src/ or pyproject.toml on the branch since the process before it began and outside "
                         f"every silence counted above; latest: "
                         + "; ".join(f"started {r['started']:%m-%d %H:%M} UTC (its last heartbeat before was committed "
                                     f"{r['before']:%m-%d %H:%M} UTC, the first after {r['after']:%m-%d %H:%M} UTC)"
                                     for r in rows[-SHOW:])
                         + ". A crash, a reboot or the bootstrap run again: the branch cannot tell which; a job "
                           "the process was in and had not claimed leaves no trace")
    return notes


def _queue(repo: Path) -> list[tuple[Path, dict]]:
    """The queued files a worker can read as jobs; the others are `check_readable`'s finding."""
    pairs = [(p, read_job(p)[0]) for p in sorted((repo / "jobs" / "queued").glob("*.yaml"))]
    return [(p, job) for p, job in pairs if job is not None]


def check_readable(repo: Path) -> list[str]:
    """A file in ``jobs/queued/`` that is not a job a worker can read (``jobfile.read_job``: not YAML, not
    a mapping, or a field of the wrong kind). Workers skip it and leave it where it is, so it would wait
    there for ever. The reason names the field and the kind of value, never the value."""
    finds = []
    for p in sorted((repo / "jobs" / "queued").glob("*.yaml")):
        _, fault = read_job(p)
        if fault:
            finds.append(f"queued: {_text(p.name, 80)} cannot be read by a worker ({fault}): every worker "
                         f"skips it and it stays in the queue; correct or delete it")
    return finds


def check_queued(repo: Path, results: list[dict], versions: dict[str, object]) -> list[str]:
    """A queued job whose teacher, parent or ensemble member is neither a committed folder in
    ``models/`` nor a finished run of the job's evaluation version can never run on any machine."""
    finds = []
    tiers = tier_names(repo)
    for p, job in _queue(repo):
        track = job.get("config") or "loop"
        if track not in versions:
            finds.append(f"queued: {p.name} names config {_text(track, 40)}, which is not a track")
            continue
        if track in tiers and job["tier"] not in tiers[track]:
            finds.append(f"queued: {p.name} names tier {_text(job['tier'], 40)}, which {track} does not have: "
                         f"no worker runs it; correct or delete it")
            continue
        ok = {r.get("id") for r in _current(results, versions[track])
              if r.get("status") == "ok" and isinstance(r.get("id"), str)}
        refs: list[object] = []
        for k in ("teacher", "init_from", "ensemble"):
            v = job.get(k)
            refs += v if isinstance(v, list) else [] if v in (None, "") else [v]
        missing = [_text(i, 80) for i in refs
                   if not (isinstance(i, str) and (i in ok or (repo / "models" / i / "fold0.pt").is_file()))]
        if missing:
            finds.append(f"queued: {p.name} waits for {', '.join(missing[:SHOW])}: not in models/ and not a finished "
                         f"run of {track} {versions[track]}, so no worker can run it")
    return finds


def _trains(tier: object, model: object, train: object, job: dict) -> str | None:
    """What a job trains and with which seed, as one comparable string; None if it cannot be said. A job
    that starts from another run (``init_from``) has that run's shape whatever its ``model`` says, so the
    shape is left out for it. ``kind`` is a label (jobs/README.md) and is left out, like ``note``."""
    if not isinstance(tier, str) or not isinstance(train, dict):
        return None
    if job.get("init_from") is None and not isinstance(model, dict):
        return None
    try:
        seed = int(job.get("seed", 1337))
    except (TypeError, ValueError):
        return None
    return json.dumps({"tier": tier, "model": None if job.get("init_from") is not None else model, "train": train,
                       "seed": seed, **{k: job.get(k) for k in ("teacher", "init_from", "sparsity", "width")}},
                      sort_keys=True, default=str)


def check_repeats(repo: Path, results: list[dict], versions: dict[str, object]) -> list[str]:
    """A queued training job that is a finished run of its evaluation version over again: same tier,
    shape, training settings, teacher, parent, sparsity / width AND seed. A seed fixes a run (jobs/README.md,
    'Seeds'; measured 2026-12-03), so such a job returns that run's numbers for its GPU minutes. The
    worker's own proposals are redrawn when they repeat a result (``worker.propose``); a job written by
    hand is not checked by anything else. The queued job is filled in from its track's tier preset and
    train defaults, the finished run is taken as it recorded itself (``model`` / ``train`` of the result).
    Two queued jobs that are each other's repeat are named too. Measurements (``quantize``,
    ``ensemble``) are left alone: one is repeated on purpose when its int8 file is wanted. A job or
    result that cannot be read this way is skipped, never guessed at."""
    cfgs = {}
    for p in sorted((repo / "configs").glob("loop*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and isinstance(cfg.get("tiers"), dict) and isinstance(cfg.get("train"), dict):
            cfgs[p.stem] = cfg
    ran: dict[object, dict[str, str]] = {}
    for r in sorted(results, key=lambda r: str(r.get("finished", ""))):
        job = r.get("job")
        if r.get("status") != "ok" or not isinstance(job, dict) or not isinstance(r.get("id"), str):
            continue
        if isinstance(r.get("eval_version", 1), bool) or not isinstance(r.get("eval_version", 1), int | str):
            continue   # a version is a number or a name; anything else is of no version (and may not hash)
        key = _trains(r.get("tier"), r.get("model"), r.get("train"), job)
        if key is not None:
            ran.setdefault(r.get("eval_version", 1), {}).setdefault(key, r["id"])
    finds = []
    seen: dict[tuple[str, str], str] = {}
    for p, job in _queue(repo):
        track = job.get("config") or "loop"
        if not isinstance(track, str) or track not in versions or track not in cfgs:
            continue
        if job.get("quantize") is not None or job.get("ensemble") is not None:
            continue
        tier = cfgs[track]["tiers"].get(job.get("tier")) if isinstance(job.get("tier"), str) else None
        if not isinstance(tier, dict) or not isinstance(tier.get("model"), dict):
            continue
        if any(job.get(k) is not None and not isinstance(job.get(k), dict) for k in ("model", "train")):
            continue
        key = _trains(job["tier"], {**tier["model"], **(job.get("model") or {})},
                      {**cfgs[track]["train"], **(job.get("train") or {})}, job)
        if key is None:
            continue
        seed = int(job.get("seed", 1337))
        first = ran.get(versions[track], {}).get(key)
        if first is not None:
            finds.append(f"queued: {p.name} repeats the finished run {_text(first, 80)} of {track} {versions[track]} "
                         f"(same configuration and seed {seed}): a seed fixes a run, so it would return that "
                         f"run's numbers")
        elif (track, key) in seen:
            finds.append(f"queued: {p.name} repeats the queued job {seen[(track, key)]} (same configuration and "
                         f"seed {seed}): one of the two is enough")
        else:
            seen[(track, key)] = p.name
    return finds


def report(repo: Path = REPO, now: datetime | None = None, claimed=claimed_at,
           history=git_history, started=started_after, beats=heartbeat_history,
           changes=src_changes) -> tuple[list[str], list[str]]:
    """(findings, notes) for the whole repository."""
    now = now or datetime.now(UTC)
    results = [r for r in load_results(repo) if isinstance(r, dict)]
    finds, notes = check_workers(repo, now)
    versions = tracks(repo)
    for track, version in versions.items():
        f, n = check_failures(results, track, version)
        finds += f
        notes += n
        finds += check_same_basis(results, track, version)
        finds += check_fold_sums(results, track, version)
        finds += check_ensembles(results, track, version)
        done = Counter(r.get("status") for r in _current(results, version))
        notes.append(f"{track} {version}: {done.get('ok', 0)} finished, {done.get('measured', 0)} measured, "
                     f"{done.get('error', 0)} failed")
    finds += check_running(repo, results, now, claimed)
    finds += check_readable(repo)
    finds += check_queued(repo, results, versions)
    finds += check_repeats(repo, results, versions)
    notes += check_history(repo, now, history, started, beats, changes)
    return finds, notes


def main(repo: Path = REPO) -> int:
    finds, notes = report(repo)
    for n in notes:
        print(f"[note] {n}")
    for f in finds:
        print(f"[FINDING] {f}")
    print(f"{len(finds)} finding(s)" if finds else "HEALTHY")
    return 1 if finds else 0


if __name__ == "__main__":
    sys.exit(main())
