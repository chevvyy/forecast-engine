"""Reading a file in ``jobs/queued/`` without trusting it.

Those files are written by hand (the planner, Dev) and read by every worker before anything else in
an iteration. One that is not a mapping, or that has text where a number belongs, used to raise
there on every machine in every iteration, so no job behind it ran and none was invented
(backlog 'Model variants', item o, 2026-12-03 21:10). ``read_job`` never raises: it returns the job,
or a short reason why the file is not one. A worker skips such a file and leaves it where it is;
``python -m forecast.loop.health`` names it.

Only the TYPES of the fields of ``jobs/README.md`` are checked: enough for ``worker.step`` and
``worker.runnable`` to read the job safely. Whether a shape trains, a teacher exists or a tier is
one of the config's is decided where it always was (``runnable``, ``run_job``, ``health``). The
reason never quotes the file's content, only the field's name and what kind of value it holds.

Imports nothing heavy, so ``health`` can use it without loading torch.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import yaml

# A run id is a file and folder name on every machine (jobs/running/<id>.yaml, artifacts/<id>/).
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")
QUANTIZE = ("static", "dynamic")


def _kind(v: object) -> str:
    if v is None:
        return "empty"
    if isinstance(v, bool):
        return "a yes/no"
    if isinstance(v, (int, float)):
        return "a number"
    if isinstance(v, str):
        return "text"
    if isinstance(v, list):
        return "a list"
    if isinstance(v, dict):
        return "a mapping"
    return "something else"


def _number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _whole(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _run_id(v: object) -> bool:
    return isinstance(v, str) and ID.fullmatch(v) is not None


def _ids(v: object) -> bool:
    return isinstance(v, list) and bool(v) and all(_run_id(i) for i in v)


def _mapping(v: object) -> bool:
    return isinstance(v, dict) and all(isinstance(k, str) for k in v)


# field -> (may be left out or empty, test, what is expected). An empty value (``key:`` with nothing
# after it) counts as left out only where the code that runs the job reads it that way.
FIELDS: dict[str, tuple[bool, object, str]] = {
    "id": (False, _run_id, "a run id (letters, digits, '.', '_', '-')"),
    "tier": (False, lambda v: isinstance(v, str) and bool(v), "a tier name"),
    "config": (True, lambda v: isinstance(v, str), "a config name"),
    "model": (True, _mapping, "a mapping"),
    "train": (True, _mapping, "a mapping"),
    "teacher": (True, lambda v: v == "" or _run_id(v) or _ids(v), "a run id or a list of run ids"),
    "init_from": (True, lambda v: v == "" or _run_id(v), "a run id"),
    "sparsity": (True, lambda v: _number(v) and 0 <= v < 1, "a number from 0 to below 1"),
    "width": (True, lambda v: _whole(v) and v > 0, "a whole number above 0"),
    "quantize": (True, lambda v: isinstance(v, str) and v in QUANTIZE, "static or dynamic"),
    "ensemble": (True, _ids, "a list of run ids"),
    "seed": (False, _whole, "a whole number"),
    "max_minutes": (False, lambda v: _number(v) and v > 0, "a number above 0"),
    "min_vram_gb": (False, lambda v: _number(v) and v >= 0, "a number, 0 or more"),
    "attempts": (False, lambda v: _whole(v) and v >= 0, "a whole number"),
}
REQUIRED = ("id", "tier")


def job_fault(job: object) -> str | None:
    """Why ``job`` (a parsed queue file) is not a job a worker can read, or None if it is one."""
    if not isinstance(job, dict):
        return f"the file is {_kind(job)}, not a mapping of job fields"
    for key, (optional, good, want) in FIELDS.items():
        if key not in job:
            if key in REQUIRED:
                return f"`{key}` is missing"
            continue
        v = job[key]
        if v is None and optional:
            continue
        if not good(v):
            return f"`{key}` is {_kind(v)}; expected {want}"
    return None


def read_job(path: Path) -> tuple[dict | None, str | None]:
    """(job, None) for a readable job file, (None, reason) for anything else. Never raises."""
    try:
        job = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        return None, "the file cannot be read as YAML"
    fault = job_fault(job)
    return (job, None) if fault is None else (None, fault)
