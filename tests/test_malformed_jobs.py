"""One malformed file in ``jobs/queued/`` must not stop a worker.

Queue files are written by hand (the planner, Dev) and read by every worker before anything else in
``worker.step``. Each field of ``jobs/README.md`` is replaced in turn by text, a bool, a list, null
and a missing key, in a job that sorts before a good one; whole files that are a list, empty, not
YAML or not text are added. The worker must run the good job, every other file must stay in
``queued/`` byte for byte, and ``health`` must name exactly the files no worker can read.
"""
import random
from datetime import UTC, datetime

import yaml
from test_loop import _git, _setup

from forecast.loop import health
from forecast.loop.jobfile import job_fault, read_job
from forecast.loop.worker import Git, step

MISSING = object()
JUNK = {"text": "text", "bool": True, "list": [1, 2], "null": None, "missing": MISSING}
FIELDS = ("id", "tier", "config", "model", "train", "teacher", "init_from", "sparsity", "width", "seed",
          "min_vram_gb", "max_minutes", "quantize", "ensemble")
# A job nobody can run yet for an honest reason (its teacher and parent are on no machine), so a
# variant that is still a readable job waits in the queue like any other and trains nothing here.
BASE = {"id": "base", "tier": "nano", "model": {"d_model": 8}, "train": {"lr": 0.001}, "teacher": "gone-t",
        "init_from": "gone-p", "seed": 3, "min_vram_gb": 0, "max_minutes": 5}
# Written down independently of the code: which replacement leaves a job a worker can read.
# Text is a legitimate value where the field is a name; null counts as "left out" where the code
# that runs the job reads it that way (`job.get(k) or ...`), and nowhere else.
READABLE = {
    "text": {"id", "tier", "config", "teacher", "init_from"},
    "bool": set(),
    "list": set(),
    "null": {"config", "model", "train", "teacher", "init_from", "sparsity", "width", "quantize", "ensemble"},
    "missing": set(FIELDS) - {"id", "tier"},
}


def _variants() -> dict[str, tuple[bytes, bool]]:
    """file name -> (content, a worker can read it as a job)."""
    out: dict[str, tuple[bytes, bool]] = {}
    for field in FIELDS:
        for kind, junk in JUNK.items():
            job = dict(BASE)
            job["id"] = f"a-{field}-{kind}"
            if junk is MISSING:
                job.pop(field, None)
            else:
                job[field] = junk
            out[f"a-{field}-{kind}.yaml"] = (yaml.safe_dump(job).encode(), field in READABLE[kind])
    out["a-file-list.yaml"] = (b"- 1\n- 2\n", False)
    out["a-file-empty.yaml"] = (b"", False)
    out["a-file-text.yaml"] = (b"just a sentence\n", False)
    out["a-file-not-yaml.yaml"] = (b"id: [unclosed\ntier: {\n", False)
    out["a-file-not-text.yaml"] = (b"\xff\xfe\x00id: x", False)
    out["a-id-path.yaml"] = (yaml.safe_dump({**BASE, "id": "../../outside"}).encode(), False)
    out["a-id-number.yaml"] = (yaml.safe_dump({**BASE, "id": 20261203}).encode(), False)
    out["a-seed-float.yaml"] = (yaml.safe_dump({**BASE, "seed": 1.5}).encode(), False)
    out["a-vram-negative.yaml"] = (yaml.safe_dump({**BASE, "min_vram_gb": -1}).encode(), False)
    out["a-minutes-nan.yaml"] = (yaml.safe_dump({**BASE, "max_minutes": float("nan")}).encode(), False)
    out["a-teacher-empty-list.yaml"] = (yaml.safe_dump({**BASE, "teacher": []}).encode(), False)
    out["a-attempts-text.yaml"] = (yaml.safe_dump({**BASE, "attempts": "two"}).encode(), False)
    return out


def test_a_malformed_queue_file_stops_no_worker_stays_where_it_is_and_health_names_it(tmp_path):
    a, b = _setup(tmp_path)
    variants = _variants()
    assert len(variants) == len(FIELDS) * len(JUNK) + 12
    for name, (content, _) in variants.items():
        (b / "jobs" / "queued" / name).write_bytes(content)
    (b / "jobs" / "queued" / "q1.yaml").unlink()
    (b / "jobs" / "queued" / "z-good.yaml").write_text(yaml.safe_dump({"id": "z-good", "tier": "nano", "seed": 5}))
    _git(b, "add", "-A")
    _git(b, "commit", "-q", "-m", "queue with malformed files")
    _git(b, "push", "-q", "origin", "loop")

    rng = random.Random(0)
    s = step("wa", ["nano", "mid"], Git(a, "loop"), rng, repo=a, device="cpu", allow_cpu=True)
    assert s.startswith("loop: wa z-good ok"), s

    # Nothing but the good job left the queue, nothing was rewritten, nothing was claimed or recorded.
    left = {p.name: p.read_bytes() for p in (a / "jobs" / "queued").glob("*.yaml")}
    assert left == {name: content for name, (content, _) in variants.items()}
    assert [p.name for p in (a / "jobs" / "running").glob("*.yaml")] == []
    assert [p.name for p in (a / "jobs" / "done").glob("*.yaml")] == ["z-good.yaml"]
    assert [p.name for p in (a / "results").glob("*.json")] == ["z-good.json"]
    assert not (tmp_path / "outside.yaml").exists() and not (a.parent / "outside.yaml").exists()

    # With the queue holding nothing it can run, the worker goes on inventing its own jobs.
    s = step("wa", ["nano", "mid"], Git(a, "loop"), rng, repo=a, device="cpu", allow_cpu=True)
    assert " ok" in s and "wa-" in s, s
    assert {p.name for p in (a / "jobs" / "queued").glob("*.yaml")} == set(variants)

    # The reader agrees with the table above, file by file, and never quotes a file's content.
    for name, (_, readable) in variants.items():
        job, fault = read_job(a / "jobs" / "queued" / name)
        assert (fault is None) == readable, (name, fault)
        assert (job is None) == (fault is not None)
        assert fault is None or ("gone-t" not in fault and "outside" not in fault and "sentence" not in fault)
    assert job_fault({"id": "x", "tier": "nano"}) is None
    assert job_fault({"id": "x", "tier": "nano", "teacher": ["r1", "r2"], "seed": 11, "min_vram_gb": 2.5}) is None
    assert job_fault({"id": "x", "tier": "nano", "init_from": "r1", "quantize": "static"}) is None
    assert job_fault({"id": "x", "tier": "nano", "ensemble": ["r1", "r2"], "note": ["any"], "kind": 3}) is None

    # `health` names each file no worker can read, once, and none of the readable ones for that reason.
    finds = [f for f in health.check_readable(a) if "cannot be read by a worker" in f]
    named = {f.split()[1] for f in finds}
    assert named == {name for name, (_, readable) in variants.items() if not readable}
    assert len(finds) == len(named)
    assert any("a-seed-text.yaml" in f and "`seed` is text; expected a whole number" in f for f in finds)
    assert any("a-file-list.yaml" in f and "a list, not a mapping" in f for f in finds)
    everything, _ = health.report(a, now=datetime.now(UTC))
    assert set(finds) <= set(everything)
