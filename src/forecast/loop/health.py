"""The planner's step-2 health checks as one read-only command (loop/PLANNER.md, 'Each cycle', step 2).

  python -m forecast.loop.health            # prints one line per finding, exits 1 if there is any

It reads ``loop/workers/``, ``results/``, ``jobs/`` and ``configs/loop*.yaml`` and writes nothing. It
trains nothing, loads no bars and builds no rows (the holdout is not touched; there is no data here).
Everything it reads except the configs is worker-written data: a value of an unexpected type is
skipped or reported, never executed or trusted, and text from a result is cut and stripped before it
is printed.

A FINDING is something a cycle must act on or write down (exit code 1). A NOTE is context that needs
no action by itself (exit code 0 if there are only notes). What each check means, and what to do about
it, is in the runbook's step 2; this module only finds them.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from forecast.loop.leaderboard import load_results
from forecast.utils.common import REPO, read_json

STALE_HOURS = 6.0          # a worker not seen for this long is down
RUNNING_HOURS = 3.0        # a claim older than this is stuck (the longest tier budget is 1 hour)
VAL_TOL = 1e-6             # folds[k].val, row-weighted, against pinball.* (float32 means of the same rows)
MEMBER_TOL = 2e-4          # an ensemble member scored again against its own record (float16 checkpoints)
SHOW = 5                   # examples printed per finding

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
        if hours > STALE_HOURS:
            was = f"; it was {state} then: {_text(hb.get('detail', ''), 120)}" if state else ""
            finds.append(f"workers: {p.stem} last seen {hours:.1f} h ago ({seen.isoformat()}), limit {STALE_HOURS:g} h{was}")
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


def check_running(repo: Path, results: list[dict], now: datetime, claimed=claimed_at) -> list[str]:
    finds = []
    by_id = {r.get("id") for r in results if isinstance(r, dict)}
    for p, job in _jobs(repo / "jobs" / "running"):
        jid, worker = job.get("id", p.stem), job.get("worker")
        since = claimed(p, repo)
        hours = (now - since).total_seconds() / 3600
        what = "delete it (worker-invented)" if job.get("origin") == "worker" else "move it back to queued/"
        if jid in by_id:
            finds.append(f"running: {p.name} already has a result: {what.replace('move it back to queued/', 'move it to done/')}")
        elif hours > RUNNING_HOURS:
            finds.append(f"running: {p.name} claimed {hours:.1f} h ago by {_text(worker, 30)}, limit {RUNNING_HOURS:g} h: {what}")
        else:
            newer = [r for r in results if isinstance(r, dict) and worker and r.get("worker") == worker
                     and (_time(r.get("finished")) or since) > since + timedelta(seconds=60)]
            if newer:
                finds.append(f"running: {p.name} was claimed by {_text(worker, 30)}, which has finished "
                             f"{len(newer)} other job(s) since: {what}")
    return finds


def check_queued(repo: Path, results: list[dict], versions: dict[str, object]) -> list[str]:
    """A queued job whose teacher, parent or ensemble member is neither a committed folder in
    ``models/`` nor a finished run of the job's evaluation version can never run on any machine."""
    finds = []
    for p, job in _jobs(repo / "jobs" / "queued"):
        track = job.get("config") or "loop"
        if track not in versions:
            finds.append(f"queued: {p.name} names config {_text(track, 40)}, which is not a track")
            continue
        ok = {r.get("id") for r in _current(results, versions[track]) if r.get("status") == "ok"}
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


def report(repo: Path = REPO, now: datetime | None = None, claimed=claimed_at) -> tuple[list[str], list[str]]:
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
    finds += check_queued(repo, results, versions)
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
