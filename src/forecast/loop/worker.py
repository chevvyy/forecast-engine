"""GPU worker daemon. Run one per machine; the git branch is the only thing workers share.

  python -m forecast.loop.worker --name pc-5070ti --tiers large,mid,nano

Loop: pull -> claim a queued job that fits this machine (or invent one when the queue is empty; a
share of invented jobs goes to other tracks, see ``pick_track``) -> run it -> commit the result -> push. Files are one-per-job and one-per-worker, so pushes from two
machines never conflict; a lost claim race is detected by the rejected push and simply retried.
Exit code 3 means "code changed upstream, restart me" (the run_worker scripts do that).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from forecast.data import alpaca
from forecast.loop.jobfile import read_job
from forecast.loop.leaderboard import INT8_HOLDS, champions, load_results, promoted, promotion_settings
from forecast.loop.run_job import ENSEMBLE_MAX, artifact_dir, job_cfg, load_cfg, run_job
from forecast.models.patchnet import train_vram_gb
from forecast.serving import quantize as q8
from forecast.utils.common import REPO, device_info, read_json, release_vram, write_json
from forecast.utils.gpuload import card_util

RESTART = 3


class Git:
    def __init__(self, repo: Path, branch: str, enabled: bool = True):
        self.repo, self.branch, self.enabled = repo, branch, enabled

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, check=check)

    def sync(self) -> None:
        """Make the working tree equal to the remote branch. Local artifacts/ and data/ are ignored
        by git and survive; anything else local is discarded on purpose."""
        if not self.enabled:
            return
        self.run("fetch", "origin", self.branch)
        self.run("reset", "--hard", f"origin/{self.branch}")

    def src_rev(self) -> str:
        if not self.enabled:
            return "local"
        return self.run("rev-parse", "HEAD:src", "HEAD:pyproject.toml").stdout

    def publish(self, message: str, paths: list[str]) -> bool:
        """Commit ``paths`` and push. Returns False if the remote moved in a way we cannot rebase onto
        (for a claim that means another worker took the job)."""
        if not self.enabled:
            return True
        self.run("add", "-A", "--", *paths)
        if self.run("diff", "--cached", "--quiet", check=False).returncode == 0:
            return True
        self.run("commit", "-q", "-m", message)
        for attempt in range(6):
            if self.run("push", "origin", f"HEAD:{self.branch}", check=False).returncode == 0:
                return True
            time.sleep(2 + 3 * attempt)
            self.run("fetch", "origin", self.branch, check=False)
            if self.run("rebase", f"origin/{self.branch}", check=False).returncode != 0:
                self.run("rebase", "--abort", check=False)
                self.run("reset", "--hard", f"origin/{self.branch}")
                return False
        self.run("reset", "--hard", f"origin/{self.branch}")
        return False


def error_pause(fails: int) -> int:
    """Seconds to wait after ``fails`` failed jobs in a row. One failure costs nothing (a bad job must not
    slow the queue); a run of them is a broken machine or broken code, and retrying every few seconds
    only floods the branch with identical error results. Capped so a fix is picked up within 15 minutes."""
    return 0 if fails < 2 else min(60 * 2 ** (fails - 2), 900)


def new_id(worker: str, rng: random.Random) -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{worker}-{rng.randrange(16**4):04x}"


# A distil or prune configuration is run with at most this many seeds per eval.version. Before
# 2026-11-26 these jobs had no seed at all: 142 distil runs were 11 distinct jobs, score for score.
MAX_REPEATS = 3
# A self-invented job in a tier whose budget is at most this is not announced with a claim commit:
# nobody else can claim an id this worker just made up, and at one claim plus one result per job the
# short jobs wrote about 7 commits a minute (3000+ in four hours on 2026-11-25).
QUIET_CLAIM_MINUTES = 20


def signature(job: dict, cfg: dict, seed: bool = True) -> str:
    """What a job trains, with tier presets and train defaults filled in, so two jobs written
    differently but training the same thing compare equal. ``seed=False`` names the configuration."""
    tier = cfg["tiers"][job["tier"]]
    sig = {"tier": job["tier"], "kind": job.get("kind", "train"),
           "model": {**tier["model"], **(job.get("model") or {})},
           "train": {**cfg["train"], **(job.get("train") or {})},
           "teacher": job.get("teacher"), "init_from": job.get("init_from"), "sparsity": job.get("sparsity")}
    if job.get("width") is not None:   # structured pruning; absent otherwise, so older signatures stay as they were
        sig["width"] = job["width"]
    if seed:
        sig["seed"] = int(job.get("seed", 1337))
    return json.dumps(sig, sort_keys=True, default=str)


def fits_vram(job: dict, cfg: dict) -> bool:
    """False if training this shape would need more GPU memory than its tier allows (estimate)."""
    tier = cfg["tiers"][job["tier"]]
    limit = tier.get("max_train_vram_gb")
    if limit is None or job.get("init_from"):   # a pruned model has its parent's shape, which already ran
        return True
    batch = {**cfg["train"], **(job.get("train") or {})}.get("batch_size", 512)
    return train_vram_gb({**tier["model"], **(job.get("model") or {})}, batch) <= float(limit)


# The training settings a mutation or seed re-run takes over from the champion (the ones in the grid).
RECIPE_KEYS = ("lr", "weight_decay", "batch_size")
# A training setting a job may carry although ``configs/*.yaml -> train`` has no default for it (absent
# means once per epoch, and a default in the config would be recorded in every new result and split
# its configuration from the runs before it on the leaderboard): how often per epoch the early-stopping
# slice is scored (``trainer.eval_steps``). A champion trained with it is re-run and mutated with it.
OPTIONAL_TRAIN_KEY = "evals_per_epoch"
# The same for the model shape: ``heads`` (attention blocks instead of convolutions, ``models/patchnet.py``)
# is in no tier preset, so every convolution run's shape, signature and configuration stay as they were.
# A champion that has it is re-run and mutated with it; nothing in the grid switches it on or off.
OPTIONAL_MODEL_KEY = "heads"


def recipe(champ: dict, results: list[dict], cfg: dict, repo: Path = REPO) -> dict:
    """How a champion was made, as job fields: its non-default ``train`` settings and its ``teacher``.

    Until 2026-11-27 a mutation kept the champion's model shape only, so every mutation went back to the
    default lr and batch size and a mutation of a distilled champion lost its teacher: the search could
    not climb from a champion whose advantage was in how it was trained. A pruned champion's own
    settings are finetuning settings, so its recipe is that of the run it descends from (``init_from``,
    followed through the results of this ``eval.version``); if that run is not on record the recipe is
    empty. Results are worker-written data: only values that are in the search grid are taken over, and a
    teacher only if it is a finished run of this version whose checkpoints are on this machine."""
    ver = cfg["eval"].get("version", 1)
    by_id = {r["id"]: r for r in results if isinstance(r, dict) and isinstance(r.get("id"), str)
             and r.get("status") == "ok" and r.get("eval_version", 1) == ver}
    run, seen = champ, set()
    while True:
        job = run.get("job") if isinstance(run.get("job"), dict) else {}
        parent = job.get("init_from")
        if not parent:
            break
        if not isinstance(parent, str) or parent in seen or parent not in by_id:
            return {"train": {}}
        seen.add(parent)
        run = by_id[parent]
    out: dict = {"train": {}}
    used = run.get("train") if isinstance(run.get("train"), dict) else {}
    k = used.get(OPTIONAL_TRAIN_KEY)   # not in the grid (nothing mutates it); kept if it is a sane count
    if isinstance(k, int) and not isinstance(k, bool) and 2 <= k <= 64:
        out["train"][OPTIONAL_TRAIN_KEY] = k
    for key in RECIPE_KEYS:
        v = used.get(key)
        grid = (cfg.get("search") or {}).get(key)
        if (isinstance(v, int | float) and not isinstance(v, bool) and isinstance(grid, list) and v in grid
                and v != cfg["train"].get(key)):
            out["train"][key] = grid[grid.index(v)]
    teacher = _teachers(job.get("teacher"), set(by_id), repo)
    if teacher:
        out["teacher"] = teacher
    return out


def _teachers(ref: object, ok: set[str], repo: Path) -> str | list[str] | None:
    """A job's ``teacher`` as read from a result (worker-written data): one run id, or a list of 2 to
    ``ENSEMBLE_MAX`` different ones (a distil job with several teachers, ADR-0012). Each must be a
    finished run of this version whose checkpoints are on this machine; anything else gives None."""
    ids = ref if isinstance(ref, list) else [ref]
    if isinstance(ref, list) and not (2 <= len(ids) <= ENSEMBLE_MAX and all(isinstance(i, str) for i in ids)
                                      and len(set(ids)) == len(ids)):
        return None
    if not all(isinstance(i, str) and i in ok and artifact_dir(i, repo) for i in ids):
        return None
    return list(ids) if isinstance(ref, list) else ref


# A tier's champion is the best single run, so it is also the luckiest seed of everything tried. Before
# the worker mutates it, its configuration is run until it has this many seeds (``search.confirm_seeds``
# overrides; 1 switches the re-runs off). Same number as ``MAX_REPEATS`` on purpose.
CONFIRM_SEEDS = 3


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def rerun(champ: dict, results: list[dict], cfg: dict, repo: Path = REPO) -> dict | None:
    """The champion's own job again, without a seed: same tier, shape, training settings, teacher, parent
    and sparsity, so that its ``signature`` (and the leaderboard's configuration) is the champion's.

    Results are worker-written data, so the job is rebuilt field by field: ``model`` and ``train`` may
    only hold numbers under keys the tier preset / the train defaults already have, a teacher or parent
    must be a finished run of this ``eval.version`` whose checkpoints are on this machine, and a sparsity
    must lie inside (0, 1). Anything else returns None: the champion is then not re-run here (another
    machine, or the planner, may still do it) and the worker goes on to its usual proposals."""
    job = champ.get("job")
    tier = champ.get("tier")
    if not isinstance(job, dict) or tier not in cfg["tiers"]:
        return None
    ver = cfg["eval"].get("version", 1)
    ok = {r["id"] for r in results if isinstance(r, dict) and isinstance(r.get("id"), str)
          and r.get("status") == "ok" and r.get("eval_version", 1) == ver}
    kind = job.get("kind", "train")
    out: dict = {"tier": tier, "kind": kind if kind in ("train", "distill", "prune") else "train"}
    for key, known in (("model", {**cfg["tiers"][tier]["model"], OPTIONAL_MODEL_KEY: 0}),
                       ("train", {**cfg["train"], OPTIONAL_TRAIN_KEY: 1})):
        part = job.get(key)
        if part is None:
            continue
        if not isinstance(part, dict) or any(k not in known or not _number(v) for k, v in part.items()):
            return None
        out[key] = dict(part)
    for key in ("teacher", "init_from"):
        ref = job.get(key)
        if ref is None:
            continue
        if key == "teacher":   # one run id or a list of them
            ref = _teachers(ref, ok, repo)
            if ref is None:
                return None
        elif not isinstance(ref, str) or ref not in ok or not artifact_dir(ref, repo):
            return None
        out[key] = ref
    if job.get("sparsity") is not None:
        if not _number(job["sparsity"]) or not 0.0 < job["sparsity"] < 1.0:
            return None
        out["sparsity"] = float(job["sparsity"])
    if job.get("width") is not None:   # a narrowed champion is re-run as the same narrowing of the same parent
        if isinstance(job["width"], bool) or not isinstance(job["width"], int) or job["width"] < 1 or "init_from" not in out:
            return None
        out["width"] = job["width"]
    return out


def _shape(run: dict, tier: str, cfg: dict) -> dict:
    """The model shape a proposal starts from: the run's recorded ``model`` if it can be read, else the
    tier preset. A result is worker-written data, and until 2026-12-03 ``propose`` took ``run["model"]``
    as it stood: a champion of a tier without a holder whose ``model`` was missing, not an object, or
    held text where a number belongs raised here on every machine, in every iteration, and no job was
    invented again. Same rule as ``rerun``: only numbers, only under keys the tier preset has (and
    ``heads``), and here every preset key must be there, because a mutation changes two or three of
    them and trains the rest as they are."""
    preset = cfg["tiers"][tier]["model"]
    model = run.get("model")
    if (isinstance(model, dict) and set(preset) <= set(model)
            and all(k in preset or k == OPTIONAL_MODEL_KEY for k in model)
            and all(_number(v) for v in model.values())):
        return dict(model)
    return dict(preset)


def _with_recipe(job: dict, rec: dict) -> dict:
    """A job trained the way the champion was: with its teacher, if it had one."""
    if rec.get("teacher"):
        job["kind"], job["teacher"] = "distill", rec["teacher"]
    return job


def _draw(cfg: dict, ch: dict, tier: str, done: int, rng: random.Random, repo: Path, rec: dict) -> dict:
    s, order = cfg["search"], ["nano", "mid", "large"]
    base = _shape(ch[tier], tier, cfg)
    roll = rng.random()
    bigger = [t for t in order[order.index(tier) + 1:] if t in ch and artifact_dir(ch[t]["id"], repo)]
    if roll < s["p_distill"] and bigger:
        return {"tier": tier, "kind": "distill", "teacher": ch[rng.choice(bigger)]["id"], "model": base,
                "note": f"distil into {tier} champion shape"}
    if roll < s["p_distill"] + s["p_prune"] and artifact_dir(ch[tier]["id"], repo):
        job = {"tier": tier, "kind": "prune", "init_from": ch[tier]["id"],
               "sparsity": rng.choice(s["prune_sparsity"]), "train": {"lr": 0.0003, "max_epochs": 15},
               "note": "prune + finetune champion"}
        # A distilled model is finetuned with the teacher it was made with (``recipe`` follows
        # ``init_from`` back to the run that had one). Until 2026-11-28 the finetune had hard labels
        # only, and such prunes of a distilled model lost most of its return skill: 26 runs, large c6bc at
        # 30% to 85% scored -0.005 to +0.014 against +0.047, while the planner's prunes with the teacher
        # lost nothing at 50%. ``kind`` stays "prune": it is a label, the fields decide what runs.
        if rec.get("teacher"):
            job["teacher"] = rec["teacher"]
            job["note"] = "prune + finetune champion, with its teacher"
        return job
    model, train = base, dict(rec["train"])   # the champion's recipe; a mutated key overrides it below
    explore = 3 if done < 12 else 2
    for key in rng.sample(["d_model", "n_blocks", "kernel", "lookback", "patch", "ffn", "dropout",
                           "lr", "weight_decay", "batch_size"], k=explore):
        if key == "kernel" and model.get(OPTIONAL_MODEL_KEY):
            continue   # an attention model has no kernel: the "mutation" would be the same model again
        opts = s[key][tier] if isinstance(s[key], dict) else s[key]
        v = rng.choice(opts)
        if key == "patch":
            model["patch"], model["stride"] = v
        elif key in ("lr", "weight_decay", "batch_size"):
            train[key] = v
        else:
            model[key] = v
    if model["lookback"] < 2 * model["patch"]:
        model["patch"], model["stride"] = 4, 2
    return _with_recipe({"tier": tier, "kind": "train", "model": model, "train": train,
                         "note": f"mutation of {ch[tier]['id']}"}, rec)


def propose(cfg: dict, results: list[dict], tiers: list[str], rng: random.Random, repo: Path = REPO) -> dict:
    """Invent the next experiment. First of all, a champion whose configuration has fewer than
    ``CONFIRM_SEEDS`` seeds is run again with a new seed (``rerun``): a champion is the best of many
    single runs, and until 2026-11-27 the worker mutated it for hours before the planner's seed re-runs
    said whether it was a step or a lucky draw. Failed runs count as seeds tried, so a configuration that
    cannot be re-run is given up after the same number of attempts. Otherwise, starting from the
    tier's holder after seed noise (``leaderboard.promoted``; the single-run champion while no
    configuration of the tier has that many seeds):
    mutate it (keeping how it was trained, see
    ``recipe``), or distil a bigger champion into a smaller tier, or prune-and-finetune the champion.
    Every proposal carries a seed. A proposal is
    dropped and redrawn if the same job already has a result, if it is a distil / prune configuration
    that already ran ``MAX_REPEATS`` times, or if its training would not fit the tier's VRAM."""
    ver = cfg["eval"].get("version", 1)
    ch = champions(results, ver)
    done = sum(1 for r in results if r.get("status") == "ok")
    # Make sure every tier this worker serves has at least one run before exploring.
    missing = [t for t in tiers if t not in ch]
    if missing:
        return {"tier": missing[0], "kind": "train", "note": "tier preset (first run)"}
    exact: set[str] = set()
    repeats: dict[str, int] = {}
    seeds: dict[str, set[int]] = {}
    for r in results:
        if r.get("eval_version", 1) != ver:
            continue
        try:
            exact.add(signature(r["job"], cfg))
            key = signature(r["job"], cfg, seed=False)
        except (KeyError, TypeError, ValueError):
            continue   # results are worker-written data: skip anything malformed
        repeats[key] = repeats.get(key, 0) + 1
        seeds.setdefault(key, set()).add(int(r["job"].get("seed", 1337)))
    try:
        need = int((cfg.get("search") or {}).get("confirm_seeds", CONFIRM_SEEDS))
    except (TypeError, ValueError):
        need = CONFIRM_SEEDS
    pending = []
    for t in tiers:
        again = rerun(ch[t], results, cfg, repo)
        if again is not None and fits_vram(again, cfg):
            tried = seeds.get(signature(again, cfg, seed=False), set())
            if len(tried) < need:
                pending.append((again, tried, ch[t]["id"]))
    if pending:
        job, tried, champ_id = rng.choice(pending)
        job["seed"] = rng.choice([s for s in rng.sample(range(10**6), k=len(tried) + 1) if s not in tried])
        job["note"] = f"confirm champion {champ_id}: seed {len(tried) + 1} of {need}"
        return job
    # What is mutated, distilled from and pruned is the tier's holder after seed noise, where there is
    # one (``leaderboard.promoted``): a new single-run champion is re-run above first, and its
    # configuration replaces the holder only if its seed mean is higher by more than the noise. Until
    # 2026-11-28 the search moved to whatever single run topped the board, by any margin.
    held = promoted(results, ver, *promotion_settings(cfg))
    ch = {**ch, **{t: h["best"] for t, h in held.items() if t in ch and isinstance(h["best"].get("model"), dict)}}
    tier = rng.choice(tiers)
    rec = recipe(ch[tier], results, cfg, repo)
    for _ in range(20):
        job = _draw(cfg, ch, tier, done, rng, repo, rec)
        job["seed"] = rng.randrange(10**6)
        if job["kind"] != "train" and repeats.get(signature(job, cfg, seed=False), 0) >= MAX_REPEATS:
            continue
        if signature(job, cfg) in exact or not fits_vram(job, cfg):
            continue
        return job
    # Nothing new that fits came up: another seed of the champion's configuration is still information.
    return _with_recipe({"tier": tier, "kind": "train", "model": _shape(ch[tier], tier, cfg),
                         "train": dict(rec["train"]), "seed": rng.randrange(10**6),
                         "note": f"seed re-run of {ch[tier]['id']}"}, rec)


def track_ready(cfg: dict) -> bool:
    """Whether this machine can load a track's bars: the Alpaca source needs keys in ``.env``."""
    return cfg["data"].get("source") != "alpaca" or alpaca.available()


def pick_track(cfg: dict, rng: random.Random, repo: Path = REPO) -> tuple[str | None, dict]:
    """Which track the next self-invented job belongs to. ``search.tracks`` in the daily config gives
    other tracks a share of those jobs (``{loop_minute: 0.3}``); the rest stay daily. A track is only
    picked if its config loads, has its own ``search`` grid and ``eval.version``, and this machine can
    load its bars; otherwise the job is a daily one, so a worker without keys loses nothing.
    Returns ``(None, cfg)`` for the daily track, else the track's config name and config."""
    tracks = (cfg.get("search") or {}).get("tracks") or {}
    if not isinstance(tracks, dict) or not tracks:
        return None, cfg
    roll, acc = rng.random(), 0.0
    for name, share in tracks.items():
        try:
            acc += float(share)
            if roll >= acc:
                continue
            other = load_cfg(repo, name)
            if (other["eval"]["version"] != cfg["eval"].get("version", 1) and other["search"]
                    and set(other["tiers"]) >= set(cfg["tiers"]) and track_ready(other)):
                return str(name), other
        except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
            pass   # no such config on this branch, or an incomplete one: stay on the daily track
        break
    return None, cfg


def runnable(job: dict, cfg: dict, tiers: list[str], vram_free: float, repo: Path) -> bool:
    if job.get("tier") not in tiers:
        return False
    known = cfg.get("tiers") if isinstance(cfg, dict) else None
    tier = known.get(job["tier"]) if isinstance(known, dict) else None
    if not isinstance(tier, dict) or "min_vram_gb" not in tier or "max_minutes" not in tier:
        return False   # a tier this machine serves but the job's config does not have: it waits (`health` names it)
    if float(job.get("min_vram_gb", tier["min_vram_gb"])) > vram_free + 1e-9:
        return False
    if isinstance(job.get("ensemble"), list) and not all(isinstance(i, str) and artifact_dir(i, repo) for i in job["ensemble"]):
        return False   # an ensemble job waits for a machine that holds every member's checkpoints
    for k in ("teacher", "init_from"):   # a job waits for a machine that holds its parent and every teacher
        ref = job.get(k)
        if ref is None or ref == "":
            continue
        ids = ref if isinstance(ref, list) and k == "teacher" else [ref]
        if not ids or not all(isinstance(i, str) and artifact_dir(i, repo) for i in ids):
            return False
    return True


def shared_gpu(cfg: dict, info: dict, read=None) -> str | None:
    """Why this machine's GPU counts as in use by somebody else right now, or None.

    ``worker.busy`` in ``configs/loop.yaml`` (asked by Dev 2026-11-29: small runs only while he is using
    the card). Called between jobs, when this process holds no GPU memory worth speaking of and computes
    nothing, so what the card reports is other programs: ``vram_used_gb`` or more of its memory taken,
    or its utilisation at ``util_percent`` or more in every one of a few readings. While that holds the
    worker serves only ``worker.busy.tiers`` (nano: about half a GB and a few minutes per job); bigger
    queued jobs wait. Checked before each job only: a mid or large job that is already running when
    the card gets busy runs to its end (at most the tier's ``max_minutes``)."""
    rule = (cfg.get("worker") or {}).get("busy") or {}
    if info.get("device") != "cuda" or not rule:
        return None
    used = float(info.get("vram_total_gb", 0.0)) - float(info.get("vram_free_gb", 0.0))
    if rule.get("vram_used_gb") is not None and used >= float(rule["vram_used_gb"]):
        return f"{used:.1f} GB of VRAM in use by other programs"
    if rule.get("util_percent") is not None:
        util = (read or card_util)()
        if util is not None and util >= float(rule["util_percent"]):
            return f"GPU {util:.0f}% busy with other programs"
    return None


def step(name: str, tiers: list[str], git: Git, rng: random.Random, repo: Path = REPO,
         device: str | None = None, allow_cpu: bool = False) -> str:
    """One iteration. Returns a short status string (useful in logs and tests)."""
    git.sync()
    cfg = load_cfg(repo)
    info = device_info()
    if info["device"] == "cpu" and not allow_cpu:
        tiers = [t for t in tiers if t == "nano"]   # a CPU-only machine may still serve the phone tier
    shared = shared_gpu(cfg, info)
    if shared:
        small = (cfg.get("worker") or {}).get("busy", {}).get("tiers") or ["nano"]
        tiers = [t for t in tiers if t in small]
        info = {**info, "shared": shared}             # in the heartbeat, so the planner sees why
        if not tiers:
            return f"idle: {shared}"
    q, running, done_dir = repo / "jobs" / "queued", repo / "jobs" / "running", repo / "jobs" / "done"
    job, src = None, None
    for p in sorted(q.glob("*.yaml")):
        cand, fault = read_job(p)
        if fault:
            continue   # not a job this code can read: it stays in queued/ for the planner (`health` names it)
        try:
            cand_cfg = job_cfg(cand, repo)   # a queued job may name another track (config: loop_minute)
        except (OSError, ValueError, AttributeError, yaml.YAMLError):
            continue                         # no such config on this branch: leave the job for the planner
        if runnable(cand, cand_cfg, tiers, info["vram_free_gb"] if info["device"] == "cuda" else 0.0, repo):
            job, src, cfg = cand, p, cand_cfg
            break
    track = None
    if job is None:
        track, cfg = pick_track(cfg, rng, repo)
        usable = [t for t in tiers
                  if info["device"] != "cuda" or cfg["tiers"][t]["min_vram_gb"] <= info["vram_free_gb"]]
        if not usable:
            return "idle: GPU busy (not enough free VRAM for any tier)"
        job = propose(cfg, load_results(repo), usable, rng, repo)
        job["id"] = new_id(name, rng)
        job["origin"] = "worker"
        if track:
            job["config"] = track   # run_job, champions and the leaderboard go by the track's eval.version
    job["worker"] = name
    job["attempts"] = int(job.get("attempts", 0)) + 1
    dst = running / f"{job['id']}.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(job, sort_keys=False), encoding="utf-8")
    if src is not None:
        src.unlink()
    quiet = src is None and float(cfg["tiers"][job["tier"]]["max_minutes"]) <= QUIET_CLAIM_MINUTES
    if not quiet and not git.publish(f"loop: {name} claims {job['id']}", ["jobs"]):
        return f"lost claim race for {job['id']}"
    with Beat(name, git, str(job["id"])):   # says "alive, inside this job" once an hour; a short job says nothing
        res = run_job(job, cfg, repo, device)
    # Without this the allocator keeps the job's high-water mark and the next VRAM check sees a busy GPU
    # (2026-11-26: after one 6 GB job pc-5070ti reported 1.7 GB free and ran only nano jobs for hours).
    release_vram()
    res["worker"] = name
    res["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    write_json(repo / "results" / f"{job['id']}.json", res)
    done_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(dst), str(done_dir / dst.name))
    paths = ["jobs", "results", "loop/workers"]
    # Champion weights are small enough to commit; everything else stays in this machine's artifacts/.
    ch = champions(load_results(repo), cfg["eval"].get("version", 1))
    if res["status"] == "ok" and ch.get(job["tier"], {}).get("id") == job["id"]:
        size = sum(f.stat().st_size for f in (repo / "artifacts" / job["id"]).glob("*"))
        if size <= 80 * 2**20:
            shutil.copytree(repo / "artifacts" / job["id"], repo / "models" / job["id"], dirs_exist_ok=True)
            paths.append("models")
    if keep_int8(job, res, ch, repo):
        paths.append("models")
    heartbeat(name, info, repo, last=f"{job['id']} {res['status']}")
    msg = f"loop: {name} {job['id']} {res['status']}"
    if res["status"] == "ok":
        msg += f" tier={job['tier']} score={res['score']:+.4f}"
    if not git.publish(msg, paths):
        return f"could not push result for {job['id']} (kept locally in artifacts/)"
    return msg


def keep_int8(job: dict, res: dict, champs: dict, repo: Path) -> bool:
    """After a static ``quantize`` job on a tier's CURRENT champion: put the int8 file it made into the
    champion's committed folder as ``models/<champion>/model.int8.onnx`` (the last fold's model, like
    the float ``model.onnx`` beside it) with a note naming this measurement, if the measurement holds
    (``leaderboard.INT8_HOLDS``, fixed before the first one); if it does not hold, take away a file an
    earlier measurement left there: the latest measurement decides, as on the board. Serving loads the
    file only when asked to (``Forecaster(int8=True)``) and then quotes this measurement's numbers.
    Never a folder of its own and never a checkpoint: an int8 file cannot be taken for a run.
    Returns True if ``models/`` changed. ``res`` is the result this process has just computed."""
    q = res.get("quantize") if isinstance(res.get("quantize"), dict) else {}
    tier, parent = job.get("tier"), job.get("init_from")
    if res.get("status") != "measured" or q.get("method") != "static" or tier not in INT8_HOLDS:
        return False
    if not isinstance(parent, str) or not q8._PLAIN_ID.fullmatch(parent) or champs.get(tier, {}).get("id") != parent:
        return False
    folder, made = repo / "models" / parent, repo / "artifacts" / str(job["id"]) / "model.onnx"
    if not (folder / "model.onnx").is_file():
        return False                       # the champion's own files are not committed: nothing to sit beside
    change = (q.get("change") or {}).get("score")
    holds = (isinstance(change, int | float) and not isinstance(change, bool) and math.isfinite(change)
             and change >= INT8_HOLDS[tier])
    if holds and made.is_file():
        shutil.copyfile(made, folder / q8.INT8_FILE)
        q8.write_int8_note(folder, str(job["id"]), parent)
        return True
    had = [p for p in (folder / q8.INT8_FILE, folder / q8.INT8_NOTE) if p.exists()]
    for p in had:
        p.unlink()
    return bool(had)


# When this worker process began (the module is imported once per process, before any claim). Carried by
# every heartbeat (``heartbeat``, ``pulse``, ``Beat``), so that after a silence in the middle of a claim the
# branch can tell a process that LIVED through it (``started`` is older than the claim: the machine was
# suspended and resumed, or the job hung and came loose) from a new one (crash, reboot, the bootstrap run
# again). ``health.check_history`` reads it. A time and nothing else: nothing private.
STARTED = datetime.now(UTC).isoformat(timespec="seconds")


def heartbeat(name: str, info: dict, repo: Path, last: str = "") -> None:
    # beat_minutes tells a reader that this worker's code speaks from inside a job too (``Beat``), and after
    # how long: only then does silence from inside a job mean anything (``health.check_workers``).
    # alpaca_keys is a yes/no only: it tells the planner minute bars can be switched on for this machine.
    write_json(repo / "loop" / "workers" / f"{name}.json",
               {"worker": name, "seen": datetime.now(UTC).isoformat(timespec="seconds"), "last": last,
                "alpaca_keys": alpaca.available(), "beat_minutes": BEAT_MINUTES, "started": STARTED, **info})


# A worker that cannot run a job writes nothing: ``step`` raised (git, bars, a broken install) or
# returned "idle" (shared GPU, nothing fits) before any result. From the branch that looked the same as a
# machine that is off (2026-12-02: pc-5070ti silent for 4.4 hours, cause unknown). So a failing or idle
# worker pushes its heartbeat file at its own pace: at most one commit per ``PULSE_HOURS``, and one push
# attempt per ``PULSE_RETRY_MINUTES`` while the push itself is what fails.
PULSE_HOURS = 1.0
PULSE_RETRY_MINUTES = 10.0
PULSE_STATES = ("failing", "idle")

_NOT_PRINTABLE = re.compile(r"[^\x20-\x7e]")
_PRIVATE = (
    (re.compile(r"\S*[/\\]\S*"), "<path>"),                              # paths and URLs, POSIX or Windows
    (re.compile(r"\S+@\S+"), "<redacted>"),                               # user@host, addresses
    (re.compile(r"\S+=\S+"), "<redacted>"),                               # KEY=value (environment)
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"\b(?=[\w.-]*[A-Za-z])[\w-]+(?:\.[\w-]+)+\b"), "<name>"),  # host.names (and dotted module names)
)


def public_line(text: object, n: int = 120) -> str:
    """One line of an error that may go into a public repository: first line, printable ASCII, and
    everything that looks like a path, URL, address, KEY=value, IP or dotted host name replaced. It errs
    on the side of removing: the reader is told what kind of thing failed, the machine's log has the rest."""
    s = str(text)
    s = _NOT_PRINTABLE.sub(" ", s.splitlines()[0] if s.strip() else "")
    for pat, repl in _PRIVATE:
        s = pat.sub(repl, s)
    return " ".join(s.split())[:n]


def pulse_state(status: str) -> tuple[str, str] | None:
    """``(state, detail)`` if an iteration's status means no job could be run, else None."""
    if status.startswith("iteration failed: "):
        kind, _, rest = status[len("iteration failed: "):].partition(": ")
        return "failing", f"{public_line(kind, 40)}: {public_line(rest)}".rstrip(": ")
    if status.startswith("idle"):
        return "idle", public_line(status[len("idle"):].lstrip(": "))
    return None


def pulse(name: str, git: Git, repo: Path, status: str, memo: dict, now: datetime | None = None) -> bool:
    """Tell the branch that this worker is alive although it runs nothing. Called after every iteration.

    ``memo`` is the caller's dict between calls (when the state began, when a push was last tried).
    Nothing happens after an iteration that ran a job (``step`` wrote the heartbeat itself, without a
    ``state``), nor while the heartbeat on the branch is younger than ``PULSE_HOURS``. Otherwise the
    file is pushed with ``state`` (failing | idle), ``since`` and ``detail`` (``public_line``: the repo
    is public); the device fields are those of the last job. Never raises: a worker that cannot reach
    the remote cannot say so either, and must go on trying its real work. Returns True if it pushed."""
    now = now or datetime.now(UTC)
    found = pulse_state(status)
    if found is None:
        memo.clear()
        return False
    state, detail = found
    if memo.get("state") != state:
        memo.clear()
        memo.update(state=state, since=now)
    tried = memo.get("tried")
    if tried is not None and now - tried < timedelta(minutes=PULSE_RETRY_MINUTES):
        return False
    try:
        git.sync()   # the heartbeat as the branch has it; also drops a half-made local commit
        path = repo / "loop" / "workers" / f"{name}.json"
        try:
            old = read_json(path)
        except (OSError, ValueError):
            old = {}
        old = old if isinstance(old, dict) else {}
        try:
            seen = datetime.fromisoformat(str(old.get("seen")))
        except ValueError:
            seen = None
        if seen is not None and seen.tzinfo is not None and now - seen < timedelta(hours=PULSE_HOURS):
            return False
        memo["tried"] = now
        keep = {k: v for k, v in old.items() if k not in ("shared", "state", "since", "detail")}
        write_json(path, {**keep, "worker": name, "seen": now.isoformat(timespec="seconds"), "started": STARTED,
                          "state": state,
                          "since": memo["since"].isoformat(timespec="seconds"), "detail": detail})
        return bool(git.enabled and git.publish(f"loop: {name} heartbeat ({state})", ["loop/workers"]))
    except Exception:   # git or disk: the next iteration reports it in the local log anyway
        return False


# A worker inside a job wrote nothing either: its heartbeat is written between jobs. A machine that went
# to sleep in the middle of a claim and a job that hangs looked the same from the branch (pc-5070ti,
# the evenings of 1, 2 and 3 December 2026: three silences nobody could name). So a small thread beside
# ``run_job`` pushes ``loop/running/<name>.json`` once the job has run for ``BEAT_MINUTES``, and again
# every ``BEAT_MINUTES`` after that. Every tier's budget is at most that long, so a job that behaves
# never writes one (no extra commits in normal running); one that does is over its budget and alive.
# A file of its own, not ``loop/workers/<name>.json``: ``step`` rewrites that one in the commit that
# carries the result, and two commits changing one file could not be rebased onto each other (the
# result would be dropped). It is never deleted; a reader compares its ``seen`` with the worker's.
BEAT_MINUTES = 60.0
BEAT_RETRY_MINUTES = 10.0
BEAT_GIT_SECONDS = 60.0


def push_file(git: Git, rel: str, text: str, message: str, timeout: float = BEAT_GIT_SECONDS) -> bool:
    """Commit one file on top of the remote branch and push it, WITHOUT touching the working tree,
    the index, ``HEAD`` or the local branch: the commit is built from objects (a temporary index
    outside the repository) on whatever the remote branch is at that moment. Safe while a job runs:
    no file of ``src/`` changes on disk under the running code, as a rebase would do. Returns False
    if the push is refused (somebody pushed in between: the caller tries again later); raises if
    the remote cannot be fetched from or a git command hangs past ``timeout``."""
    def run(*args: str, data: bytes | None = None, env: dict | None = None) -> str:
        r = subprocess.run(["git", *args], cwd=git.repo, capture_output=True, input=data, env=env,
                           timeout=timeout, check=True)
        return r.stdout.decode("utf-8", "replace").strip()

    run("fetch", "origin", git.branch)
    base = run("rev-parse", "--verify", f"refs/remotes/origin/{git.branch}^{{commit}}")
    blob = run("hash-object", "-w", "--stdin", data=text.encode("utf-8"))   # bytes: no newline translation
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        run("read-tree", base, env=env)
        run("update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}", env=env)
        tree = run("write-tree", env=env)
    if tree == run("rev-parse", f"{base}^{{tree}}"):
        return True   # the branch already has exactly this file: no empty commit
    commit = run("commit-tree", tree, "-p", base, "-m", message)
    pushed = subprocess.run(["git", "push", "origin", f"{commit}:refs/heads/{git.branch}"], cwd=git.repo,
                            capture_output=True, timeout=timeout, check=False)
    return pushed.returncode == 0


class Beat:
    """``with Beat(name, git, job_id): run_job(...)``: the heartbeat of a worker that is inside a job.

    Nothing for the first ``BEAT_MINUTES``; then ``loop/running/<name>.json`` is pushed
    (``push_file``) with ``state: running``, the job's id, when it started and the minutes so far,
    and again every ``BEAT_MINUTES`` (after a failed attempt: ``BEAT_RETRY_MINUTES``). The thread never
    raises into the job, is stopped and waited for when the block ends (so it never pushes while
    ``step`` publishes), and is not started at all without git. It is a plain thread next to the
    training, not inside it: a process frozen so hard that no thread runs writes nothing."""

    def __init__(self, name: str, git: Git, job_id: str):
        self.name, self.git, self.job_id = name, git, job_id
        self.every, self.retry = BEAT_MINUTES * 60.0, BEAT_RETRY_MINUTES * 60.0
        self.pushed = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = datetime.now(UTC)

    def content(self, now: datetime) -> dict:
        return {"worker": self.name, "seen": now.isoformat(timespec="seconds"), "state": "running",
                "started": STARTED,
                "job": self.job_id, "since": self._start.isoformat(timespec="seconds"),
                "minutes": int((now - self._start).total_seconds() // 60)}

    def push(self) -> bool:
        text = json.dumps(self.content(datetime.now(UTC)), indent=2, sort_keys=True) + "\n"
        ok = push_file(self.git, f"loop/running/{self.name}.json", text,
                       f"loop: {self.name} heartbeat (running {self.job_id})")
        self.pushed += int(ok)
        return ok

    def _run(self) -> None:
        wait = self.every
        while not self._stop.wait(wait):
            try:
                ok = self.push()
            except Exception:   # no network, a refused push, a slow git: try again, never disturb the job
                ok = False
            wait = self.every if ok else self.retry

    def __enter__(self) -> Beat:
        if self.git.enabled:
            self._start = datetime.now(UTC)
            self._thread = threading.Thread(target=self._run, name="beat", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()   # bounded: every git call of the thread has a timeout


def recover(name: str, git: Git, repo: Path) -> None:
    """After a crash, hand this worker's half-run jobs back to the queue (twice at most).

    Runs once at start, outside the loop's ``try``. ``jobs/running/`` is written by every worker and
    moved by hand by the planner, so a file there that is no job (``jobfile.read_job``) is skipped
    and left where it is: it must not keep this machine from starting. ``health`` names it."""
    git.sync()
    moved = False
    for p in sorted((repo / "jobs" / "running").glob("*.yaml")):
        job, fault = read_job(p)
        if fault or job.get("worker") != name:
            continue
        target = "queued" if int(job.get("attempts", 1)) < 2 and job.get("origin") != "worker" else "done"
        shutil.move(str(p), str(repo / "jobs" / target / p.name))
        moved = True
    if moved:
        git.publish(f"loop: {name} recovers interrupted jobs", ["jobs"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tiers", default="nano,mid,large")
    ap.add_argument("--no-git", action="store_true", help="local dry run: no fetch, commit or push")
    ap.add_argument("--max-jobs", type=int, default=0, help="stop after N iterations (0 = forever)")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    git = Git(REPO, cfg["branch"], enabled=not a.no_git)
    rng = random.Random()
    recover(a.name, git, REPO)
    rev, n, fails = git.src_rev(), 0, 0
    memo: dict = {}
    while True:
        try:
            status = step(a.name, a.tiers.split(","), git, rng, allow_cpu=a.allow_cpu)
        except Exception as e:  # network blips, git hiccups: wait and carry on
            status = f"iteration failed: {type(e).__name__}: {e}"
            time.sleep(60)
        print(f"[{datetime.now(UTC):%H:%M:%S}] {status}", flush=True)
        if pulse(a.name, git, REPO, status, memo):
            print(f"heartbeat pushed ({memo.get('state')})", flush=True)
        n += 1
        if a.max_jobs and n >= a.max_jobs:
            return
        if status.startswith("idle"):
            time.sleep(300)
        fails = fails + 1 if status.endswith(" error") else 0
        git.sync()
        if git.src_rev() != rev:
            print("code changed upstream; restarting", flush=True)
            raise SystemExit(RESTART)
        if error_pause(fails):
            print(f"{fails} failed jobs in a row; waiting {error_pause(fails)} s", flush=True)
            time.sleep(error_pause(fails))


if __name__ == "__main__":
    main()
