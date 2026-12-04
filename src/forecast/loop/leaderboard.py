"""Derive champions and the leaderboard from results/*.json. Nothing here is stored state: any machine
can recompute it, so two workers never fight over a shared file.

  python -m forecast.loop.leaderboard          # rewrites experiments/LEADERBOARD.md
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

from forecast.utils.common import REPO, read_json

TIERS = ["nano", "mid", "large"]


def load_results(repo: Path = REPO) -> list[dict]:
    out = []
    for p in sorted((repo / "results").glob("*.json")):
        try:
            r = read_json(p)
        except Exception:
            continue
        if isinstance(r, dict):   # a result is an object; a file holding anything else is not one
            out.append(r)
    return out


def _score(r: object) -> float | None:
    """A result's ``score`` if it is a finite number, else None. Results are worker-written files and
    every ranking below reads them: text, a bool (which Python would take as 1.0 or 0.0), a list, NaN,
    an integer too large for a float or no score at all is not a score, and such a result is left out
    of champions, configurations, holders and the run tables instead of raising in the worker's
    ``propose`` (which would stop every proposal on every machine)."""
    v = r.get("score") if isinstance(r, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        return v if math.isfinite(v) else None
    except OverflowError:
        return None


def champions(results: list[dict], eval_version: int | None = None) -> dict[str, dict]:
    """Best run per tier by score among runs that finished and fit the tier budget.
    ``score`` is the mean skill against the best baseline on returns and on volatility."""
    best: dict[str, dict] = {}
    for r in results:
        if r.get("status") != "ok" or not r.get("fits_tier"):
            continue
        if _score(r) is None:
            continue   # nothing compares greater than NaN: such a champion would never be replaced
        if eval_version is not None and r.get("eval_version", 1) != eval_version:
            continue   # scores from a different evaluation protocol are not comparable
        t = r.get("tier")
        if not isinstance(t, str):
            continue   # worker-written: a tier that is not a name is no tier (and may not be hashable)
        if not isinstance(r.get("id"), str):
            continue   # nor is a run without a name a champion: nothing could load, re-run or cite it
        if t not in best or r["score"] > best[t]["score"]:
            best[t] = r
    return best


def config_key(r: dict) -> str:
    """What a run trained, without its seed: tier, model shape, training settings as the run recorded
    them (presets and defaults already filled in), teacher, parent and sparsity. ``kind`` is left out
    because it is only a label (jobs/README.md). Results are worker-written data: anything that is not
    the expected type is ignored, which at worst puts a malformed run in a group of its own."""
    job = r.get("job") if isinstance(r.get("job"), dict) else {}
    part = {k: r.get(k) if isinstance(r.get(k), dict) else job.get(k) for k in ("model", "train")}
    return json.dumps({"tier": r.get("tier"), **part,
                       **{k: job.get(k) for k in ("teacher", "init_from", "sparsity")}},
                      sort_keys=True, default=str)


def configurations(results: list[dict], eval_version: int | str | None = None, min_seeds: int = 2) -> list[dict]:
    """Runs grouped into configurations (``config_key``) and scored by the MEAN over their seeds.

    The single-run board ranks the luckiest seed of everything tried, so its top score overstates the
    configuration behind it (by about two seed-sd on 2026-11-25). A configuration counts here only with
    ``min_seeds`` different seeds; two runs with one seed are one draw (before 2026-11-26 distil jobs had
    no seed and repeated score for score), and the first to finish is kept. Same filter as ``champions``:
    finished, inside the tier budget, finite score, this ``eval_version``. ``sd`` is the sample standard
    deviation. Best mean first; ``runs`` are in order of finishing, so ``runs[0]`` is the first run."""
    groups: dict[str, dict[int, dict]] = {}
    for r in sorted(results, key=lambda r: str(r.get("finished", ""))):
        if r.get("status") != "ok" or not r.get("fits_tier"):
            continue
        if _score(r) is None or not isinstance(r.get("id"), str):
            continue   # an id that is not a name (it need not be hashable) names no run: see ``champions``
        if eval_version is not None and r.get("eval_version", 1) != eval_version:
            continue
        job = r.get("job") if isinstance(r.get("job"), dict) else {}
        try:
            seed = int(job.get("seed", 1337))
        except (TypeError, ValueError):
            continue
        groups.setdefault(config_key(r), {}).setdefault(seed, r)
    out = []
    for by_seed in groups.values():
        runs = list(by_seed.values())
        if len(runs) < max(min_seeds, 1):
            continue
        scores = [r["score"] for r in runs]
        def mean(k: str, runs: list[dict] = runs) -> float:
            vals = [r[k] for r in runs if isinstance(r.get(k), int | float) and math.isfinite(r[k])]
            return statistics.fmean(vals) if vals else math.nan
        out.append({"tier": runs[0].get("tier"), "n": len(runs), "mean": statistics.fmean(scores),
                    "sd": statistics.stdev(scores) if len(runs) > 1 else math.nan,
                    "min": min(scores), "max": max(scores),
                    "skill_ret": mean("skill_ret"), "skill_vol": mean("skill_vol"),
                    "best": max(runs, key=lambda r: r["score"]), "runs": runs})
    return sorted(out, key=lambda c: -c["mean"])


# A configuration takes a tier over only if its seed mean beats the holder's by more than this many
# standard errors of the difference of two seed means (``search.promote_z`` overrides).
PROMOTE_Z = 2.0


def _parent_id(c: dict) -> str | None:
    """The run a configuration's runs all started from (``job.init_from``), or None."""
    job = c["runs"][0].get("job") if isinstance(c["runs"][0].get("job"), dict) else {}
    p = job.get("init_from")
    return p if isinstance(p, str) and p else None


def lineage_values(results: list[dict], eval_version: int | str | None = None) -> dict[str, dict]:
    """``config_key`` -> ``{"value", "luck", "n_eff"}``: what a configuration is worth as a challenger.

    For a configuration trained from scratch that is its seed mean over ``n`` independent seeds. The
    runs of a prune / finetune configuration (``init_from``) all start from ONE parent run's weights:
    their sd (0.0003 where the tier's seed sd is 0.0012) is not seed noise, and their mean carries the
    parent's luck, because the parent is the best seed of its configuration (workers prune the holder's
    best run). Measured 2026-11-29 on minute mid: the same 30% prune from the worst, middle and best
    seed gained +0.0024 / +0.0014 / +0.0014 over its parent RUN, so over independent parents it was
    worth +0.0352 where its seed mean said +0.0362; the same day a 30% prune of the luckiest daily nano
    seed took that tier. So for such a configuration

      value = seed mean - luck,   luck = parent run's score - value of the parent's configuration,

    which is the parent configuration's value plus the gain over the parent run, and it counts as ONE
    draw (``n_eff`` 1) however many seeds it has. A chain (a prune of a prune) is followed back to a
    run trained from scratch. A parent that is missing, failed, of another version or part of a loop
    (results are worker-written data) gives luck 0: unknown, and still one draw."""
    confs = configurations(results, eval_version, min_seeds=1)
    key_of = {r.get("id"): config_key(r) for c in confs for r in c["runs"]}
    by_key = {config_key(c["runs"][0]): c for c in confs}
    run = {r.get("id"): r for c in confs for r in c["runs"]}
    out: dict[str, dict] = {}

    def value(key: str, seen: frozenset[str]) -> dict:
        if key in out:
            return out[key]
        c = by_key[key]
        pid = _parent_id(c)
        if pid is None:
            v = {"value": c["mean"], "luck": 0.0, "n_eff": c["n"]}
        elif pid not in key_of or key_of[pid] in seen or key_of[pid] == key:
            v = {"value": c["mean"], "luck": 0.0, "n_eff": 1}
        else:
            luck = run[pid]["score"] - value(key_of[pid], seen | {key})["value"]
            v = {"value": c["mean"] - luck, "luck": luck, "n_eff": 1}
        out[key] = v
        return v

    for k in by_key:
        value(k, frozenset())
    return out


def promoted(results: list[dict], eval_version: int | str | None = None, min_seeds: int = 3,
             z: float = PROMOTE_Z) -> dict[str, dict]:
    """Per tier, the configuration that holds it once seed noise is taken into account.

    ``champions`` gives a tier to the best single run, which is the luckiest seed of everything tried,
    and to a configuration whose mean is 0.001 above another's although one seed moves a score by
    0.002 to 0.004. Here a configuration counts only once it has ``min_seeds`` different seeds, and it
    takes the tier from the holder only if its value is higher by more than
    ``z * noise * sqrt(1/n_new + 1/n_holder)``, the standard error of the difference of the two means.
    ``noise`` is the MEDIAN seed sd of the tier's confirmed configurations: one sd from 3 seeds is too
    rough to use alone (0.0002 to 0.010 on 2026-11-27), and the median keeps one unstable configuration
    from setting the bar for all the others.

    A configuration's value is its seed mean and ``n`` its seeds, except for a prune / finetune of one
    parent run (``lineage_values``, since 2026-11-29): there the parent's luck is taken off, it counts
    as one draw, and its sd stays out of ``noise`` (unless the tier has nothing else). Until then a
    prune of the luckiest seed could take a tier on that seed's luck, and the next mutation, trained
    once from scratch, had to beat a mean that included a second training round.

    Nothing is stored: configurations are taken in the order in which their ``min_seeds``-th seed
    finished, the first one holds the tier, and each later one is compared with the holder of that
    moment using the means over all seeds on record now. So the answer can depend on the order (a
    configuration just inside the margin never takes over, and a later one must beat the holder, not
    it), which is what a threshold means. The first run of a configuration that topped the single-run
    board is part of its mean, so a mean still flatters a configuration found by search; ``z`` = 2
    leaves room for that. A tier without a confirmed configuration is absent from the result.
    Each value is the ``configurations`` entry plus ``value``, ``luck``, ``n_eff``, ``noise``,
    ``margin`` (what the next challenger of the same count must exceed) and ``challengers``
    (confirmed, higher value, inside the margin)."""
    if min_seeds < 2 or not math.isfinite(z) or z < 0:
        return {}
    worth = lineage_values(results, eval_version)
    confs = [{**c, **worth[config_key(c["runs"][0])]}
             for c in configurations(results, eval_version, min_seeds=min_seeds)]
    out: dict[str, dict] = {}
    for t in TIERS:
        cs = sorted((c for c in confs if c["tier"] == t),
                    key=lambda c: (str(c["runs"][min_seeds - 1].get("finished", "")), str(c["runs"][0].get("id"))))
        if not cs:
            continue
        independent = [c["sd"] for c in cs if _parent_id(c) is None]
        noise = statistics.median(independent or [c["sd"] for c in cs])
        def margin(a: dict, b: dict, noise: float = noise) -> float:
            return z * noise * math.sqrt(1 / a["n_eff"] + 1 / b["n_eff"])
        holder = cs[0]
        for c in cs[1:]:
            if c["value"] > holder["value"] + margin(c, holder):
                holder = c
        out[t] = {**holder, "noise": noise, "margin": margin(holder, holder),
                  "challengers": [c for c in cs if c is not holder and c["value"] > holder["value"]]}
    return out


def promotion_settings(cfg: dict) -> tuple[int, float]:
    """``(min_seeds, z)`` for ``promoted`` from a track's config: ``search.confirm_seeds`` (the seeds a
    champion is re-run to anyway) and ``search.promote_z``. Anything unreadable gives the defaults."""
    s = cfg.get("search") if isinstance(cfg.get("search"), dict) else {}
    try:
        seeds = int(s.get("confirm_seeds", 3))
    except (TypeError, ValueError):
        seeds = 3
    try:
        z = float(s.get("promote_z", PROMOTE_Z))
    except (TypeError, ValueError):
        z = PROMOTE_Z
    return seeds, z


def _made_by(r: dict) -> str:
    job = r.get("job") if isinstance(r.get("job"), dict) else {}
    if job.get("init_from"):
        if job.get("width") is not None:   # structured pruning: whole channels removed (compress.narrow)
            return f"narrowed to d_model {job['width']} from {job['init_from']}"
        return f"prune {job.get('sparsity')} of {job['init_from']}"
    if isinstance(job.get("teacher"), list):   # several teachers: the student learned from their mean (ADR-0012)
        return f"distilled from the mean of {len(job['teacher'])} teachers ({', '.join(map(str, job['teacher']))})"
    return f"distilled from {job['teacher']}" if job.get("teacher") else "trained directly"


def scored_against(r: dict) -> str:
    """'return baseline / volatility baseline' a run was scored against, from the result. A result from
    before 2026-11-29 has no ``ret_baseline``: returns were scored against the unconditional quantiles;
    one from before the minute track has no ``vol_baseline`` either: HAR or unconditional, not recorded.
    Results are worker-written data: anything but a short plain name is shown as '?'."""
    def name(v: object, default: str) -> str:
        if v is None:
            return default
        return v if isinstance(v, str) and v.replace("_", "").isalnum() and len(v) <= 24 else "?"
    return f"{name(r.get('ret_baseline'), 'unconditional')} / {name(r.get('vol_baseline'), 'har or unconditional')}"


# How far an int8 model's score may fall below its float parent's on the same validation rows and still
# "hold" (quantize jobs, run_job). Written into loop/PLANNER.md on 2026-11-30 05:15, BEFORE the first real
# measurement arrived: the tiers' seed sd on version 3, rounded. Not to be moved after looking.
INT8_HOLDS = {"nano": -0.002, "mid": -0.002, "large": -0.001}
_PLAIN_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")


def measurements(results: list[dict], eval_version: int | str | None = None) -> list[dict]:
    """int8 measurements (``status: measured``, quantize jobs) of finished runs of this version, one per
    parent and method (the latest), in tier order. Display only: nothing here competes, is promoted or is
    proposed from. Results are worker-written data: a row is taken only if its parent is a plain name of
    an ``ok`` run of the same version and tier and every number is a finite number; anything else is
    left out. ``holds`` = the score fell by no more than ``INT8_HOLDS`` of the tier; ``buys`` names what
    the int8 file gains (a smaller file, a faster forecast on the measuring machine's CPU)."""
    def num(v: object) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
    ok = {r.get("id"): r for r in results if r.get("status") == "ok" and isinstance(r.get("id"), str)
          and (eval_version is None or r.get("eval_version", 1) == eval_version)}
    champs = {c["id"] for c in champions(results, eval_version).values()}
    rows: dict[tuple, dict] = {}
    for r in sorted((r for r in results if r.get("status") == "measured"), key=lambda r: str(r.get("finished", ""))):
        q = r.get("quantize") if isinstance(r.get("quantize"), dict) else {}
        fl, chg = (q.get(k) if isinstance(q.get(k), dict) else {} for k in ("float", "change"))
        parent, method, tier = q.get("parent"), q.get("method"), r.get("tier")
        if eval_version is not None and r.get("eval_version", 1) != eval_version:
            continue
        if not isinstance(parent, str) or not _PLAIN_ID.fullmatch(parent) or parent not in ok:
            continue
        if method not in ("static", "dynamic") or tier not in INT8_HOLDS or ok[parent].get("tier") != tier:
            continue
        v = {"float_score": num(fl.get("score")), "score": num(r.get("score")), "change": num(chg.get("score")),
             "float_bytes": num(fl.get("onnx_bytes")), "bytes": num(r.get("onnx_bytes")),
             "float_ms": num(fl.get("cpu_ms_per_forecast")), "ms": num(r.get("cpu_ms_per_forecast")),
             "ret_loss": num(chg.get("ret_loss")), "vol_loss": num(chg.get("vol_loss"))}
        if any(x is None for x in v.values()) or v["float_bytes"] <= 0 or v["float_ms"] <= 0:
            continue
        buys = [w for w, yes in (("smaller file", v["bytes"] < v["float_bytes"]),
                                 ("faster forecast", v["ms"] < v["float_ms"])) if yes]
        rows[(TIERS.index(tier), parent, method)] = {
            **v, "tier": tier, "parent": parent, "method": method, "champion": parent in champs,
            "limit": INT8_HOLDS[tier], "holds": v["change"] >= INT8_HOLDS[tier], "buys": buys}
    return [rows[k] for k in sorted(rows)]


# How far an ensemble's score must be above its MEAN member's, on the same validation rows, to count as
# "helps" (ensemble jobs, run_job). Written into loop/PLANNER.md on 2026-12-01 09:10, BEFORE the first real
# measurement: the tiers' seed sd on version 3, rounded, the same sizes as INT8_HOLDS. The change is never
# negative (the pinball loss is convex), so only its size is read. Not to be moved after looking.
ENSEMBLE_HELPS = {"nano": 0.002, "mid": 0.002, "large": 0.001}


def ensembles(results: list[dict], eval_version: int | str | None = None) -> list[dict]:
    """Ensemble measurements (``status: measured`` with an ``ensemble`` block) of this version, in tier
    order, then by time. Display only. Results are worker-written data: a row is taken only if every
    member is a plain name of an ``ok`` run of the same version and every number is a finite number.
    ``helps`` = the score is above the mean member's by at least ``ENSEMBLE_HELPS`` of the tier AND not
    below the best member's; ``fits`` = the whole ensemble (summed sizes and times) fits the tier."""
    def num(v: object) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
    ok = {r.get("id") for r in results if r.get("status") == "ok" and isinstance(r.get("id"), str)
          and (eval_version is None or r.get("eval_version", 1) == eval_version)}
    rows = []
    for r in sorted((r for r in results if r.get("status") == "measured"), key=lambda r: str(r.get("finished", ""))):
        e = r.get("ensemble") if isinstance(r.get("ensemble"), dict) else {}
        mem = e.get("members") if isinstance(e.get("members"), list) else []
        mean, chg, vb = (e.get(k) if isinstance(e.get(k), dict) else {} for k in ("mean_member", "change", "vs_best"))
        tier, rid = r.get("tier"), r.get("id")
        if eval_version is not None and r.get("eval_version", 1) != eval_version:
            continue
        ids = [m.get("id") for m in mem if isinstance(m, dict)]
        if (len(ids) < 2 or len(ids) != len(mem) or tier not in ENSEMBLE_HELPS
                or not isinstance(rid, str) or not _PLAIN_ID.fullmatch(rid)
                or not all(isinstance(i, str) and _PLAIN_ID.fullmatch(i) and i in ok for i in ids)):
            continue
        v = {"score": num(r.get("score")), "skill_ret": num(r.get("skill_ret")), "skill_vol": num(r.get("skill_vol")),
             "mean": num(mean.get("score")), "change": num(chg.get("score")), "vs_best": num(vb.get("score")),
             "params": num(r.get("params")), "ms": num(r.get("cpu_ms_per_forecast"))}
        if any(x is None for x in v.values()):
            continue
        rows.append((TIERS.index(tier), {
            **v, "id": rid, "tier": tier, "n": len(ids), "members": ids, "limit": ENSEMBLE_HELPS[tier],
            "helps": v["change"] >= ENSEMBLE_HELPS[tier] and v["vs_best"] >= 0, "fits": r.get("fits_tier") is True}))
    return [m for _, m in sorted(rows, key=lambda x: x[0])]


# The reading rule of the "second round" (a prune + finetune of a finished run, with its teacher), written
# into experiments/LOG.md on 2026-12-01 21:10 BEFORE the runs it was made for (d1 to d7) had run: the round
# helps a recipe only if its mean gain over all pruned parents of the recipe is above this many standard
# errors of those gains. Not to be moved after looking.
ROUND_HELPS_Z = 2.0


def second_rounds(results: list[dict], eval_version: int | str | None = None) -> list[dict]:
    """The prune round measured parent by parent. Display only: nothing is ranked, promoted or proposed
    from it.

    A tier's best single runs are prunes of its recipe's luckiest seed, and ``lineage_values`` takes that
    luck off by a rule. Where the same round was run on SEVERAL seeds of one recipe, its gain can be read
    directly instead: gain = the mean of a parent's prunes minus that parent RUN's own score.

    One entry per (recipe, round) with at least two pruned parents. The recipe is the ``config_key`` of
    the parent runs, which must be runs of this version that did not start from another run themselves
    (seeds of a prune share one grandparent: they are not independent parents). The round is everything
    in the prunes' ``config_key`` but the parent: shape, training settings, teacher, sparsity (none = a
    finetune without pruning, the round's control). Same
    filter as ``champions`` on both sides; prunes of one parent with one seed are one draw (the first to
    finish is kept); structured pruning (``width``) changes the shape and is left out. Results are
    worker-written data: a parent that is not a plain name of such a run, or a sparsity that is not a
    number, is left out.

    ``mean_gain`` is over parents, ``se`` its standard error (sample sd / sqrt(parents)), ``helps`` =
    ``mean_gain > ROUND_HELPS_Z * se``. Parents were not chosen at random (workers prune a recipe's best
    run first), and a lucky parent has less to gain, so with few parents the mean leans low."""
    conf = configurations(results, eval_version, min_seeds=1)
    scratch = {r.get("id"): r for c in conf if _parent_id(c) is None for r in c["runs"]
               if isinstance(r.get("id"), str) and _PLAIN_ID.fullmatch(r["id"])}
    groups: dict[tuple[str, str], dict[str, dict]] = {}
    for c in conf:
        pid, first = _parent_id(c), c["runs"][0]
        job = first.get("job") if isinstance(first.get("job"), dict) else {}
        if pid is None or pid not in scratch or job.get("width") is not None or scratch[pid].get("tier") != c["tier"]:
            continue
        sp = job.get("sparsity")
        if sp is not None and not (isinstance(sp, int | float) and not isinstance(sp, bool) and math.isfinite(sp)):
            continue
        this = json.loads(config_key(first))
        this.pop("init_from", None)
        groups.setdefault((config_key(scratch[pid]), json.dumps(this, sort_keys=True, default=str)), {})[pid] = c
    out = []
    for (_, round_json), by_parent in groups.items():
        if len(by_parent) < 2:
            continue
        rnd = json.loads(round_json)
        rnd.pop("sparsity", None)
        rows = sorted(({"parent": scratch[pid], "n": c["n"], "mean": c["mean"],
                        "gain": c["mean"] - scratch[pid]["score"]} for pid, c in by_parent.items()),
                      key=lambda x: (-x["parent"]["score"], x["parent"]["id"]))
        gains = [x["gain"] for x in rows]
        se = statistics.stdev(gains) / math.sqrt(len(gains))
        first = next(iter(by_parent.values()))["runs"][0]
        job = first.get("job") if isinstance(first.get("job"), dict) else {}
        out.append({"tier": rows[0]["parent"].get("tier"), "recipe": _made_by(rows[0]["parent"]),
                    "recipe_key": config_key(rows[0]["parent"]), "sparsity": job.get("sparsity"),
                    "round_key": json.dumps(rnd, sort_keys=True, default=str),
                    "parents": rows, "mean_gain": statistics.fmean(gains), "se": se,
                    "helps": statistics.fmean(gains) > ROUND_HELPS_Z * se})
    for g, extra in zip(out, _recipe_differences([(g["tier"], g["recipe"], g["recipe_key"]) for g in out]), strict=True):
        g["recipe"] += extra
    return sorted(out, key=lambda g: (TIERS.index(g["tier"]) if g["tier"] in TIERS else len(TIERS),
                                      -len(g["parents"]), g["parents"][0]["parent"]["id"]))


_PLAIN_FIELD = re.compile(r"[A-Za-z0-9_]{1,24}")
_PLAIN_VALUE = re.compile(r"[A-Za-z0-9_.-]{1,24}")


def _recipe_differences(recipes: list[tuple[str, str, str]]) -> list[str]:
    """What to add to each recipe label so that two recipes of one tier do not read as one. Display only.

    ``recipes`` are (tier, label, ``config_key``) per round group. ``_made_by`` names a recipe by its
    teacher alone, so two recipes taught by one run (large d_model 256 and 384, both from n3) carried
    the same label on the round tables. Where DIFFERENT keys share a tier and a label, the fields of
    ``model`` and ``train`` whose values differ between those keys are added, e.g. "; d_model 256"; a
    label that is already unique gets nothing. Keys come from results, which are worker-written data:
    only a finite number or a short plain name is shown ('?' otherwise, nothing where the field is
    absent), and a field whose name is not a short plain name is not shown at all."""
    def fields(key: str) -> dict[tuple[str, str], object]:
        try:
            parsed = json.loads(key)
        except ValueError:
            return {}
        return {(part, name): v for part in ("model", "train") if isinstance(parsed, dict)
                and isinstance(parsed.get(part), dict) for name, v in parsed[part].items()}

    def shown(v: object) -> str:
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, int | float):
            return f"{v:g}" if math.isfinite(v) else "?"
        return v if isinstance(v, str) and _PLAIN_VALUE.fullmatch(v) else "?"

    same: dict[tuple[str, str], dict[str, dict]] = {}
    for tier, label, key in recipes:
        same.setdefault((tier, label), {}).setdefault(key, fields(key))
    out = []
    for tier, label, key in recipes:
        group = same[(tier, label)]
        if len(group) < 2:
            out.append("")
            continue
        names = sorted({n for f in group.values() for n in f})
        differ = [n for n in names if _PLAIN_FIELD.fullmatch(n[1])
                  and len({json.dumps(f.get(n), sort_keys=True, default=str) for f in group.values()}) > 1]
        parts = [f"{n[1]} {shown(group[key][n])}" for n in differ if group[key].get(n) is not None]
        out.append("; " + ", ".join(parts) if parts else "")
    return out


def round_recipes(results: list[dict], eval_version: int | str | None = None) -> list[dict]:
    """Each recipe AFTER a second round, next to the recipe as it was trained. Display only: nothing is
    ranked, promoted or proposed from it (whether ``promoted`` should use it is a change of the promotion
    rule, to be written down with its threshold before this table is read for that purpose).

    The holder table counts every pruned parent as a configuration of its own, worth one draw, so a
    round run on five parents of one recipe never shows as ONE thing with five draws. Here it does: one
    entry per group of ``second_rounds`` (same filters, same order). ``mean_after`` is the mean over
    parents of each parent's mean after the round (a parent with three prunes counts once: its prunes
    share its weights), ``sd`` the sample sd between parents, ``n`` the parents. ``recipe_mean`` /
    ``recipe_sd`` / ``recipe_n`` are the unpruned recipe over ALL its seeds, ``parents_mean`` the pruned
    parents' own scores: where not every seed was pruned the parents are a chosen subset (the best seed
    is pruned first), so ``mean_after - recipe_mean`` holds that choice as well as the round, and
    ``mean_after - parents_mean`` is the round alone (the ``mean_gain`` of ``second_rounds``)."""
    recipes = {config_key(c["runs"][0]): c for c in configurations(results, eval_version, min_seeds=1)}
    out = []
    for g in second_rounds(results, eval_version):
        rec = recipes.get(g["recipe_key"])
        if rec is None:
            continue
        after = [x["mean"] for x in g["parents"]]
        out.append({"tier": g["tier"], "recipe": g["recipe"], "sparsity": g["sparsity"], "n": len(after),
                    "mean_after": statistics.fmean(after), "sd": statistics.stdev(after),
                    "parents_mean": statistics.fmean(x["parent"]["score"] for x in g["parents"]),
                    "recipe_mean": rec["mean"], "recipe_sd": rec["sd"], "recipe_n": rec["n"]})
    return out


def round_controls(results: list[dict], eval_version: int | str | None = None, min_seeds: int = 2) -> list[dict]:
    """A prune round against its control on ONE parent run. Display only: nothing is ranked, promoted or
    proposed from it.

    ``second_rounds`` reads a round's gain over the parent; that gain holds the extra training as well
    as the pruning. The control is the same round without the pruning (same shape, training settings
    and teacher, no ``sparsity``). One entry per parent run and sparsity where both the prune and the
    control have at least ``min_seeds`` seeds on that parent: the two seed means, ``diff`` = prune mean
    minus control mean, ``se`` = the standard error of that difference (sqrt(sd_p^2/n_p + sd_c^2/n_c),
    sample sds), and ``adds`` = ``diff > ROUND_HELPS_Z * se``, the rule written into the control jobs
    of 2026-12-02 before they ran. Same filters as ``second_rounds`` (parents are runs of this version
    that did not start from another run; no structured pruning; odd parents and sparsities left out).
    All runs on a row share the parent's weights, so a row says what pruning adds on THAT run: several
    parents of one recipe are several rows, not one pooled test."""
    conf = configurations(results, eval_version, min_seeds=1)
    scratch = {r.get("id"): r for c in conf if _parent_id(c) is None for r in c["runs"]
               if isinstance(r.get("id"), str) and _PLAIN_ID.fullmatch(r["id"])}
    groups: dict[tuple[str, str], dict[float | None, dict]] = {}
    for c in conf:
        pid, first = _parent_id(c), c["runs"][0]
        job = first.get("job") if isinstance(first.get("job"), dict) else {}
        if pid is None or pid not in scratch or job.get("width") is not None or scratch[pid].get("tier") != c["tier"]:
            continue
        sp = job.get("sparsity")
        if sp is not None and not (isinstance(sp, int | float) and not isinstance(sp, bool) and math.isfinite(sp)):
            continue
        this = json.loads(config_key(first))
        this.pop("init_from", None)
        this.pop("sparsity", None)
        groups.setdefault((pid, json.dumps(this, sort_keys=True, default=str)), {})[None if sp is None else float(sp)] = c
    out = []
    for (pid, _), by_sp in groups.items():
        ctl = by_sp.get(None)
        if ctl is None or ctl["n"] < max(min_seeds, 2):
            continue
        for sp, pr in by_sp.items():
            if sp is None or pr["n"] < max(min_seeds, 2):
                continue
            se = math.sqrt(pr["sd"] ** 2 / pr["n"] + ctl["sd"] ** 2 / ctl["n"])
            diff = pr["mean"] - ctl["mean"]
            out.append({"tier": scratch[pid].get("tier"), "parent": scratch[pid], "sparsity": sp,
                        "prune_n": pr["n"], "prune_mean": pr["mean"], "prune_sd": pr["sd"],
                        "control_n": ctl["n"], "control_mean": ctl["mean"], "control_sd": ctl["sd"],
                        "diff": diff, "se": se, "adds": diff > ROUND_HELPS_Z * se})
    return sorted(out, key=lambda x: (TIERS.index(x["tier"]) if x["tier"] in TIERS else len(TIERS),
                                      x["parent"]["id"], x["sparsity"]))


def round_pairs(results: list[dict], eval_version: int | str | None = None) -> list[dict]:
    """A prune round against its control over the COMMON parents of one recipe. Display only: nothing is
    ranked, promoted or proposed from it.

    ``round_controls`` speaks for one parent run (seeds against seeds on the same weights). This is the
    recipe-wide reading, the rule written into the control jobs i6 to i8 on 2026-12-02 before they ran:
    "prune gain minus control gain, parent by parent". One entry per pair of ``second_rounds`` groups
    of one recipe that differ ONLY in the pruning (same shape, training settings and teacher; one has a
    ``sparsity``, the other none) and share at least two parents. Per common parent, ``diff`` = the
    mean of its prunes minus the mean of its controls (each parent's runs are averaged first and count
    once; the parent's own score cancels, so this is the difference of the two gains). ``mean_diff`` is
    over those parents, ``se`` its standard error (sample sd / sqrt(parents)), ``adds`` =
    ``mean_diff > ROUND_HELPS_Z * se``. Parents that have only one of the two rounds are left out, so
    the row can rest on fewer parents than either round's own row. Same filters as ``second_rounds``."""
    groups = second_rounds(results, eval_version)
    controls = {(g["recipe_key"], g["round_key"]): g for g in groups if g["sparsity"] is None}
    out = []
    for g in groups:
        ctl = controls.get((g["recipe_key"], g["round_key"]))
        if g["sparsity"] is None or ctl is None:
            continue
        after = {x["parent"]["id"]: x["mean"] for x in ctl["parents"]}
        rows = [{"parent": x["parent"], "prune_mean": x["mean"], "control_mean": after[x["parent"]["id"]],
                 "diff": x["mean"] - after[x["parent"]["id"]]} for x in g["parents"] if x["parent"]["id"] in after]
        if len(rows) < 2:
            continue
        diffs = [x["diff"] for x in rows]
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        out.append({"tier": g["tier"], "recipe": g["recipe"], "recipe_key": g["recipe_key"],
                    "round_key": g["round_key"], "sparsity": g["sparsity"], "parents": rows,
                    "mean_diff": statistics.fmean(diffs), "se": se,
                    "adds": statistics.fmean(diffs) > ROUND_HELPS_Z * se})
    return out


def _plain(v: object) -> str:
    """A run id or tier as a board cell: a short plain name, else '?' (results are worker-written)."""
    return v if isinstance(v, str) and _PLAIN_ID.fullmatch(v) else "?"


def _cell(v: object, spec: str) -> str:
    """A number from a result as a board cell in the format ``spec``: '?' unless it is a finite number
    that is not a bool."""
    if isinstance(v, bool) or not isinstance(v, int | float):
        return "?"
    try:
        return spec.format(v) if math.isfinite(v) else "?"
    except (OverflowError, ValueError):
        return "?"


def parse_since(text: str) -> datetime:
    """``--since``: an ISO time WITH an offset (the repository has no naive datetimes)."""
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise ValueError(f"--since needs an offset, e.g. 2026-12-02T04:10:00+00:00, got {text!r}")
    return t


def since_counts(results: list[dict], eval_version: int | str | None, since: datetime) -> dict[str, int]:
    """Results of this version whose ``finished`` is after ``since``, by kind: what a planner cycle
    reports as "runs since last cycle". A result without a readable ``finished`` with an offset is not
    counted (results are worker-written data)."""
    out = {"finished": 0, "measured": 0, "failed": 0}
    for r in results:
        if eval_version is not None and r.get("eval_version", 1) != eval_version:
            continue
        try:
            t = datetime.fromisoformat(r.get("finished"))
        except (TypeError, ValueError):
            continue
        if t.tzinfo is None or t <= since:
            continue
        s = r.get("status")
        out["finished" if s == "ok" else "measured" if s == "measured" else "failed"] += 1
    return out


SINCE_ORIGINS = ("planner", "worker")


def since_table(results: list[dict], eval_version: int | str | None, since: datetime,
                held: dict[str, dict] | None = None) -> list[dict]:
    """What a planner cycle used to tabulate by hand: the finished runs of this version after ``since``,
    per tier and ``job.origin`` (``planner`` / ``worker``; anything else, or none, is ``other``): how
    many, their mean and best score, and how many are above the tier holder's value (``promoted``;
    ``above`` is None where the tier has no holder). Counted as in ``since_counts``: ``status: ok``
    with a ``finished`` that carries an offset; of those only a known tier and a finite number as
    score (results are worker-written data: a bool, a string or NaN is no score). A single run set
    against a holder's seed mean is above it by luck about as often as not when it is no better, so
    the count is a description. Display only: it ranks and promotes nothing."""
    held = held or {}
    groups: dict[tuple[str, str], list[float]] = {}
    for r in results:
        if r.get("status") != "ok" or (eval_version is not None and r.get("eval_version", 1) != eval_version):
            continue
        try:
            t = datetime.fromisoformat(r.get("finished"))
        except (TypeError, ValueError):
            continue
        tier, score = r.get("tier"), r.get("score")
        if t.tzinfo is None or t <= since or not isinstance(tier, str) or tier not in TIERS:
            continue
        if _score(r) is None:
            continue
        job = r.get("job") if isinstance(r.get("job"), dict) else {}
        origin = job.get("origin") if isinstance(job.get("origin"), str) and job.get("origin") in SINCE_ORIGINS else "other"
        groups.setdefault((tier, origin), []).append(float(score))
    out = []
    for t in TIERS:
        value = held.get(t, {}).get("value")
        for o in (*SINCE_ORIGINS, "other"):
            xs = groups.get((t, o))
            if xs:
                out.append({"tier": t, "origin": o, "n": len(xs), "mean": statistics.fmean(xs), "best": max(xs),
                            "holder_value": value,
                            "above": None if value is None else sum(1 for x in xs if x > value)})
    return out


def render(results: list[dict], eval_version: int | None = None, min_seeds: int = 3,
           z: float = PROMOTE_Z, since: datetime | None = None) -> str:
    ok = [r for r in results if r.get("status") == "ok"
          and (eval_version is None or r.get("eval_version", 1) == eval_version)]
    ch = champions(results, eval_version)
    # ``measured`` = a quantize job (run_job): the int8 version of another run, scored on the same rows.
    # A measurement, not a trained run: it is counted here and competes nowhere.
    n_ens = sum(1 for r in results if r.get("status") == "measured" and isinstance(r.get("ensemble"), dict))
    measured = sum(1 for r in results if r.get("status") == "measured") - n_ens
    failed = sum(1 for r in results if r.get("status") not in ("ok", "measured"))
    other = len(results) - len(ok) - failed - measured - n_ens   # finished under another eval.version: not comparable
    head = f"{len(results)} runs recorded, {len(ok)} finished, {failed} failed."
    if eval_version is not None:
        # Distinct ``config_key``s among the finished runs: the "configurations tried" of the planner's log.
        head = (f"Evaluation version {eval_version}: {len(ok)} finished runs in {len({config_key(r) for r in ok})} "
                f"configurations. All versions: {len(results)} runs "
                f"recorded, {failed} failed, {other} finished under other versions (not comparable, not shown).")
    if measured:
        head += f" {measured} int8 measurements of finished runs (quantize jobs) are not runs and are not ranked."
    if n_ens:
        head += f" {n_ens} ensemble measurements (ensemble jobs) are not runs and are not ranked."
    if since is not None:
        n = since_counts(results, eval_version, since)
        head += (f" Since {since.isoformat(timespec='minutes')}: {n['finished']} finished, {n['measured']} measured, "
                 f"{n['failed']} failed" + (f" (version {eval_version})." if eval_version is not None else "."))
    lines = ["# Leaderboard", "", head,
             "Skill = 1 - model pinball / best-baseline pinball on purged walk-forward validation folds.",
             "Positive means better than the baseline. The final holdout is not used here.",
             "'Baselines' names the return / volatility baseline that had the lowest loss and that the run",
             "is therefore scored against (candidates are fixed per evaluation version: see the note on",
             "versions in loop/PLANNER.md).",
             "Every run in this table was selected on the same validation folds, so the best score is",
             "biased upward by the number of runs tried; only the final holdout settles it.", "",
             "## Champions", "",
             "| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    def row(r: dict) -> str:
        # A run is on this table for its score, tier and id (``champions`` and ``top`` below read those
        # safely). Every other cell is worker-written too: one that is not a finite number is shown as
        # '?' instead of raising, which until 2026-12-03 left the planner without any board at all.
        dm = r.get("dm") if isinstance(r.get("dm"), dict) else {}
        p = dm.get("all")[1] if isinstance(dm.get("all"), list) and len(dm.get("all")) == 2 else None
        kb = _cell(r.get("onnx_bytes"), "{}")
        return (f"| {_plain(r.get('tier'))} | {_plain(r.get('id'))} | {r['score']:+.4f} "
                f"| {_cell(r.get('skill_ret'), '{:+.4f}')} | {_cell(r.get('skill_vol'), '{:+.4f}')} "
                f"| {scored_against(r)} | {_cell(p, '{:.3f}')} | {_cell(r.get('params'), '{:,}')} "
                f"| {'?' if kb == '?' else format(r['onnx_bytes'] / 1024, '.0f')} "
                f"| {_cell(r.get('cpu_ms_per_forecast'), '{}')} | {_cell(r.get('peak_vram_gb'), '{}')} |")
    lines += [row(ch[t]) for t in TIERS if t in ch] or ["| (none yet) | | | | | | | | | | |"]
    int8 = measurements(results, eval_version)
    if int8:
        lines += ["", "## int8 versions of finished runs (measured, not ranked)", "",
                  "A quantize job trains nothing: it quantises a finished run's fold models to int8 and scores",
                  "them on the same validation rows, against the same baselines, next to the float models. 'Holds'",
                  "= the score fell by no more than the tier's limit, which was fixed before the first measurement",
                  "(nano and mid 0.002, large 0.001). File size is the ONNX file; forecast time is one forecast on",
                  "one CPU thread of the machine that measured (a desktop CPU, not a phone). None of these is a",
                  "run: no champion, holder, parent or teacher is ever an int8 file.", "",
                  "| Tier | Parent run | Method | Float score | int8 score | Change | Return loss | Vol loss | Holds "
                  "| File KB (float -> int8) | Forecast ms (float -> int8) | Buys |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {m['tier']} | {m['parent']}{' (champion)' if m['champion'] else ''} | {m['method']} "
                  f"| {m['float_score']:+.4f} | {m['score']:+.4f} | {m['change']:+.4f} | {m['ret_loss']:+.2%} "
                  f"| {m['vol_loss']:+.2%} | {'yes' if m['holds'] else 'NO'} "
                  f"| {m['float_bytes'] / 1024:.0f} -> {m['bytes'] / 1024:.0f} ({m['bytes'] / m['float_bytes'] - 1:+.0%}) "
                  f"| {m['float_ms']:.3f} -> {m['ms']:.3f} ({m['ms'] / m['float_ms'] - 1:+.0%}) "
                  f"| {', '.join(m['buys']) or 'nothing'} |" for m in int8]
    ens = ensembles(results, eval_version)
    if ens:
        lines += ["", "## Ensembles of finished runs (measured, not ranked)", "",
                  "An ensemble job trains nothing: fold by fold it averages the quantile forecasts of several",
                  "finished runs of this version and scores the average on the same validation rows, against the",
                  "same baselines. 'Mean member' is the members' own fold models scored alone on those rows: what",
                  "one run is expected to score. The gain over it is never negative (the pinball loss is convex),",
                  "so its sign says nothing. 'Helps' = the gain is at least the tier's limit, fixed before the",
                  "first measurement (nano and mid 0.002, large 0.001), and the ensemble is not below its best",
                  "member. Parameters and forecast time are sums over the members; 'Fits tier' is asked of the",
                  "sum. None of these is a run: no champion, holder, parent or teacher is ever an ensemble.", "",
                  "| Tier | Measurement | Members | Score | Return skill | Vol skill | Mean member | Gain | Against best member "
                  "| Helps | Params | CPU ms | Fits tier |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {m['tier']} | {m['id']} | {m['n']} | {m['score']:+.4f} | {m['skill_ret']:+.4f} | {m['skill_vol']:+.4f} "
                  f"| {m['mean']:+.4f} | {m['change']:+.4f} | {m['vs_best']:+.4f} | {'yes' if m['helps'] else 'no'} "
                  f"| {m['params']:,.0f} | {m['ms']:.3f} | {'yes' if m['fits'] else 'NO'} |" for m in ens]
    for t in TIERS:
        top = sorted((r for r in ok if r.get("tier") == t and _score(r) is not None), key=lambda r: -r["score"])[:10]
        if top:
            lines += ["", f"## Top {t} runs", "",
                      "| Tier | Run | Score | Return skill | Vol skill | Baselines | DM p (all) | Params | ONNX KB | CPU ms | Peak VRAM GB |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"] + [row(r) for r in top]
    confs = configurations(results, eval_version)
    if confs:
        lines += ["", "## Configurations by seed mean", "",
                  "One row per configuration (same shape, training settings, teacher / parent) that ran with at",
                  "least 2 different seeds, ranked by the mean over its seeds: the tables above rank single runs,",
                  "and the best single run is the luckiest seed. A score difference smaller than the sd column is",
                  "noise. Up to 10 per tier. Still selected on the validation folds, like everything here."]
    for t in TIERS:
        top = [c for c in confs if c["tier"] == t][:10]
        if top:
            lines += ["", f"### {t}", "",
                      "| Mean score | sd | Seeds | Min | Max | Mean return skill | Mean vol skill | Best run | How it was made |",
                      "|---|---|---|---|---|---|---|---|---|"]
            lines += [f"| {c['mean']:+.4f} | {c['sd']:.4f} | {c['n']} | {c['min']:+.4f} | {c['max']:+.4f} "
                      f"| {c['skill_ret']:+.4f} | {c['skill_vol']:+.4f} | {c['best']['id']} | {_made_by(c['best'])} |"
                      for c in top]
    rounds = second_rounds(results, eval_version)
    if rounds:
        lines += ["", "## Second round by parent", "",
                  "The prune round (prune + finetune of a finished run, with its teacher) where it was run on two",
                  "or more seeds of one recipe, and its control (the finetune without pruning) likewise. Gain =",
                  "the mean of the runs started from a parent ('Mean after') minus that parent run's own",
                  f"score. The round 'helps' a recipe only if the mean gain over its parents is above {ROUND_HELPS_Z:g}",
                  "standard errors of those gains (fixed 2026-12-01, before the runs made for it). Parents were",
                  "not chosen at random: the best seed is pruned first, and a lucky parent has less to gain.",
                  "Where a recipe has a prune round and its control on two or more common parents, a row 'minus",
                  "finetune only' follows: the mean over those parents of prune mean minus control mean, and",
                  f"'the pruning adds something' only above {ROUND_HELPS_Z:g} standard errors of it (rule written into the",
                  "control jobs on 2026-12-02 before they ran).",
                  "A measurement of the round; nothing is ranked or promoted from it.", "",
                  "| Tier | Recipe (parents) | Round | Parent run | Parent score | Seeds | Mean after | Gain |",
                  "|---|---|---|---|---|---|---|---|"]
        pairs = {(q["recipe_key"], q["round_key"], q["sparsity"]): q for q in round_pairs(results, eval_version)}
        for g in rounds:
            sp = "finetune only" if g["sparsity"] is None else f"prune {g['sparsity']:g}"
            lines += [f"| {g['tier']} | {g['recipe']} | {sp} | {x['parent']['id']} | {x['parent']['score']:+.4f} "
                      f"| {x['n']} | {x['mean']:+.4f} | {x['gain']:+.4f} |" for x in g["parents"]]
            lines.append(f"| {g['tier']} | {g['recipe']} | {sp} | **all {len(g['parents'])} parents** | | | "
                         f"| **{g['mean_gain']:+.4f}** (se {g['se']:.4f}; helps: {'yes' if g['helps'] else 'no'}) |")
            q = pairs.get((g["recipe_key"], g["round_key"], g["sparsity"]))
            if q:
                lines.append(f"| {g['tier']} | {g['recipe']} | {sp} minus finetune only "
                             f"| **{len(q['parents'])} common parents** | | | | **{q['mean_diff']:+.4f}** "
                             f"(se {q['se']:.4f}; the pruning adds something: {'yes' if q['adds'] else 'no'}) |")
        lines += ["", "## Recipes after the second round", "",
                  "The same rounds, one row each: the recipe after the round over its parents (a parent's",
                  "runs are averaged first and count as one draw; sd is between parents) next to the recipe",
                  "as trained, over all its seeds. Where fewer parents than seeds were pruned they are a",
                  "chosen subset (the best seed first): compare 'Mean after' with 'Those parents before'",
                  "for the round alone, with 'Recipe as trained' only when every seed was pruned. Nothing",
                  "is ranked or promoted from this table, and no holder is decided on it.", "",
                  "| Tier | Recipe | Round | Parents | Mean after | sd | Those parents before | Recipe as trained | sd | Seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for q in round_recipes(results, eval_version):
            sp = "finetune only" if q["sparsity"] is None else f"prune {q['sparsity']:g}"
            lines.append(f"| {q['tier']} | {q['recipe']} | {sp} | {q['n']} | {q['mean_after']:+.4f} | {q['sd']:.4f} "
                         f"| {q['parents_mean']:+.4f} | {q['recipe_mean']:+.4f} | {q['recipe_sd']:.4f} | {q['recipe_n']} |")
    controls = round_controls(results, eval_version)
    if controls:
        lines += ["", "## Prune against its control, by parent", "",
                  "What the pruning adds to a second round beyond the extra training: on one parent run, the",
                  "seeds of a prune round next to the seeds of the same round without pruning (same training",
                  "settings and teacher). Difference = prune mean minus control mean; the prune 'adds",
                  f"something' only if it is above {ROUND_HELPS_Z:g} standard errors of that difference (rule written into",
                  "the control jobs on 2026-12-02 before they ran). Every run on a row starts from the same",
                  "weights: a row speaks for that parent run, not for its recipe. A measurement; nothing is",
                  "ranked or promoted from it.", "",
                  "| Tier | Parent run | Parent score | Round | Seeds | Prune mean | sd | Control seeds | Control mean | sd "
                  "| Difference | se | Adds something |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x['tier']} | {x['parent']['id']} | {x['parent']['score']:+.4f} | prune {x['sparsity']:g} "
                  f"| {x['prune_n']} | {x['prune_mean']:+.4f} | {x['prune_sd']:.4f} | {x['control_n']} "
                  f"| {x['control_mean']:+.4f} | {x['control_sd']:.4f} | {x['diff']:+.4f} | {x['se']:.4f} "
                  f"| {'yes' if x['adds'] else 'no'} |" for x in controls]
    held = promoted(results, eval_version, min_seeds, z)
    if since is not None:
        # Under the head's "Since ..." line, above the champions: the same runs by tier and origin.
        rows = since_table(results, eval_version, since, held)
        if rows:
            at = lines.index("## Champions")
            lines[at:at] = [
                f"## Finished runs since {since.isoformat(timespec='minutes')}", "",
                "By tier and by who wrote the job (the planner's queue or the worker's own proposals). 'Above the",
                "holder' counts single runs above the value of the tier's holder ('Tier holders after seed noise'):",
                "one run against a seed mean, so a run that is no better is above it about as often as not. A",
                "description of the cycle: it ranks and promotes nothing.", "",
                "| Tier | Origin | Runs | Mean score | Best score | Holder's value | Above the holder |",
                "|---|---|---|---|---|---|---|",
                *(f"| {x['tier']} | {x['origin']} | {x['n']} | {x['mean']:+.4f} | {x['best']:+.4f} | "
                  + ("- | - |" if x["above"] is None else f"{x['holder_value']:+.4f} | {x['above']} |") for x in rows),
                ""]
    if held:
        lines += ["", "## Tier holders after seed noise", "",
                  f"The configuration that holds each tier when a newcomer needs {min_seeds} seeds and a value",
                  f"above the holder's by more than {z:g} standard errors of the difference (noise = median seed",
                  "sd of the tier's confirmed configurations). Workers mutate, distil and prune from these, not",
                  "from the luckiest single run. 'Value' is the seed mean, except for a prune or finetune of one",
                  "parent run: its seeds share that run's weights, so the parent run's luck (its score minus its",
                  "own configuration's value) is taken off and it counts as 1 draw. 'Inside the margin' lists",
                  "confirmed configurations with a higher value that did not clear it: not shown to be better,",
                  "not shown to be worse.", "",
                  "| Tier | Value | Mean score | sd | Seeds | Draws | Best run | How it was made | Noise | Margin "
                  "| Inside the margin |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in TIERS:
            if t in held:
                h = held[t]
                inside = ", ".join(f"{c['best']['id']} ({c['value']:+.4f}; mean {c['mean']:+.4f} over {c['n']})"
                                   if c["n_eff"] != c["n"] else f"{c['best']['id']} ({c['mean']:+.4f} over {c['n']})"
                                   for c in h["challengers"])
                lines.append(f"| {t} | {h['value']:+.4f} | {h['mean']:+.4f} | {h['sd']:.4f} | {h['n']} | {h['n_eff']} "
                             f"| {h['best']['id']} | {_made_by(h['best'])} | {h['noise']:.4f} | {h['margin']:.4f} "
                             f"| {inside or '-'} |")
    return "\n".join(lines) + "\n"


def closed_note(version: int | str, current: int | str) -> str:
    """Head note of the board of a version that no longer runs (``--version``)."""
    return (f"> Board of evaluation version {version}, which is closed: the current version of this track is\n"
            f"> {current}. Scores of different versions are measured against different baselines, bars or folds\n"
            "> (loop/PLANNER.md, 'Data pin and evaluation versions') and are never compared with each other.\n\n")


if __name__ == "__main__":
    import argparse

    from forecast.loop.run_job import load_cfg

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="loop", help="track: loop (daily, default) or e.g. loop_minute")
    ap.add_argument("--version", default=None,
                    help="a closed evaluation version of the track (2, minute-2): writes LEADERBOARD[_track]_v<n>.md")
    ap.add_argument("--since", default=None, type=parse_since,
                    help="an ISO time with offset (the last planner cycle): the head line then counts the results "
                         "finished after it")
    args = ap.parse_args()
    name = args.config
    cfg = load_cfg(REPO, name)
    ver = cfg["eval"].get("version", 1)
    # One file per track, so minute and daily scores are never read side by side as if comparable.
    out = "LEADERBOARD.md" if name == "loop" else f"LEADERBOARD_{name.removeprefix('loop_')}.md"
    if args.version is not None and str(args.version) != str(ver):
        old = int(args.version) if isinstance(ver, int) else str(args.version)
        n = re.search(r"(\d+)$", str(old))
        if n is None:
            raise SystemExit(f"not a version of this track: {args.version!r}")
        text = render(load_results(), old, *promotion_settings(cfg), since=args.since)
        text = text.replace("# Leaderboard\n\n", "# Leaderboard\n\n" + closed_note(old, ver), 1)
        out = out.removesuffix(".md") + f"_v{n.group(1)}.md"
    else:
        text = render(load_results(), ver, *promotion_settings(cfg), since=args.since)
    (REPO / "experiments" / out).write_text(text, encoding="utf-8")
    print(text)
