"""One malformed file in ``jobs/running/`` must not keep a worker from starting, and a queued job that
names a tier its own config does not have must not stop one that is running.

Backlog 'Model variants', item p: the two trusting reads left after item o. ``worker.recover`` runs
once at start, outside the loop's ``try``, over every file in ``jobs/running/`` (written by every
worker, moved by hand by the planner); ``worker.runnable`` looked the job's tier up in the job's
config without asking whether it is there.
"""
import random
from datetime import UTC, datetime

import yaml
from test_loop import _git, _setup

from forecast.loop import health
from forecast.loop.worker import Git, recover, step

CLAIM = {"tier": "nano", "seed": 5, "worker": "wa", "attempts": 1}
# file name -> content. None of these is a job; the first sorts before every real claim.
BAD = {
    "a-list.yaml": b"- 1\n- 2\n",
    "a-empty.yaml": b"",                      # a claim cut off while it was being written
    "a-text.yaml": b"just a sentence\n",
    "a-not-yaml.yaml": b"id: [unclosed\ntier: {\n",
    "a-not-text.yaml": b"\xff\xfe\x00id: x",
    "a-attempts.yaml": yaml.safe_dump({**CLAIM, "id": "a-attempts", "attempts": "two"}).encode(),
    "a-no-tier.yaml": yaml.safe_dump({"id": "a-no-tier", "worker": "wa", "secret-looking": "gone-t"}).encode(),
}


def test_a_malformed_claim_keeps_no_worker_from_starting_and_a_tier_its_config_lacks_stops_none(tmp_path):
    a, b = _setup(tmp_path)
    run, queue = b / "jobs" / "running", b / "jobs" / "queued"
    for name, content in BAD.items():
        (run / name).write_bytes(content)
    (run / "r-back.yaml").write_text(yaml.safe_dump({**CLAIM, "id": "r-back"}))                      # crashed once
    (run / "r-twice.yaml").write_text(yaml.safe_dump({**CLAIM, "id": "r-twice", "attempts": 2}))     # crashed twice
    (run / "r-own.yaml").write_text(yaml.safe_dump({**CLAIM, "id": "r-own", "origin": "worker"}))    # its own invention
    other = yaml.safe_dump({**CLAIM, "id": "r-other", "worker": "wb"}).encode()
    (run / "r-other.yaml").write_bytes(other)
    # A second track whose config has no mid tier, and a job for it that names mid, sorted first.
    small = yaml.safe_load((b / "configs" / "loop.yaml").read_text())
    small["eval"]["version"] = "small-1"
    small["tiers"] = {"nano": small["tiers"]["nano"]}
    (b / "configs" / "loop_small.yaml").write_text(yaml.safe_dump(small))
    odd = yaml.safe_dump({"id": "a-tier", "tier": "mid", "config": "loop_small", "seed": 5}).encode()
    (queue / "a-tier.yaml").write_bytes(odd)
    vram = yaml.safe_dump({"id": "a-tier-vram", "tier": "mid", "config": "loop_small", "min_vram_gb": 0}).encode()
    (queue / "a-tier-vram.yaml").write_bytes(vram)
    (queue / "q1.yaml").unlink()
    _git(b, "add", "-A")
    _git(b, "commit", "-q", "-m", "claims that are no jobs")
    _git(b, "push", "-q", "origin", "loop")

    ga = Git(a, "loop")
    recover("wa", ga, a)   # raised AttributeError on a-list.yaml before item p: the worker never started

    # Its own readable claims are handed back or closed as before; nothing else moved or changed.
    left = {p.name: p.read_bytes() for p in (a / "jobs" / "running").glob("*.yaml")}
    assert left == {**BAD, "r-other.yaml": other}
    assert {p.name for p in (a / "jobs" / "queued").glob("*.yaml")} == {"a-tier.yaml", "a-tier-vram.yaml", "r-back.yaml"}
    assert {p.name for p in (a / "jobs" / "done").glob("*.yaml")} == {"r-twice.yaml", "r-own.yaml"}

    # The worker then runs the job it handed back, although a job with an unknown tier sorts before it
    # (KeyError 'mid' in `runnable` before item p), and goes on inventing its own.
    rng = random.Random(0)
    s = step("wa", ["nano", "mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)
    assert s.startswith("loop: wa r-back ok"), s
    s = step("wa", ["nano", "mid"], ga, rng, repo=a, device="cpu", allow_cpu=True)
    assert " ok" in s and "wa-" in s, s
    assert {p.name: p.read_bytes() for p in (a / "jobs" / "queued").glob("*.yaml")} == {
        "a-tier.yaml": odd, "a-tier-vram.yaml": vram}
    assert {p.name: p.read_bytes() for p in (a / "jobs" / "running").glob("*.yaml")} == {**BAD, "r-other.yaml": other}

    # `health` names each claim that is no job, once and without quoting it, and both queued jobs.
    now = datetime.now(UTC)
    finds = [f for f in health.check_running(a, [], now) if "cannot be read as a job" in f]
    assert {f.split()[1] for f in finds} == set(BAD) and len(finds) == len(BAD)
    assert all("delete it" in f and "gone-t" not in f and "sentence" not in f for f in finds)
    assert any("a-attempts.yaml" in f and "`attempts` is text" in f for f in finds)
    assert any("a-empty.yaml" in f and "the file is empty" in f for f in finds)
    assert not any("r-other.yaml" in f for f in finds)
    everything, _ = health.report(a, now=now)
    assert set(finds) <= set(everything)
    tiers = [f for f in everything if "names tier mid, which loop_small does not have" in f]
    assert {f.split()[1] for f in tiers} == {"a-tier.yaml", "a-tier-vram.yaml"}
    assert health.tier_names(a)["loop_small"] == {"nano"} and "mid" in health.tier_names(a)["loop"]
