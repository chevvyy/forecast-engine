"""One malformed field in one result file must not stop anything that reads the results.

Results are worker-written files. Every worker reads all of them before it invents a job
(``worker.propose``), and the planner reads all of them for the boards, the cards and ``health``.
``tests/test_leaderboard.py`` covers a score that is not a number; this test covers every other field:
each field of one result (top level, ``job``, ``model``, ``train``, ``dm``) is replaced in turn by text,
a bool, a list, null and a missing key, for four different victims (a bystander, a tier's champion,
a tier holder's best run, a tier's only run), and nothing may raise or change what is said about the
other results.
"""
import copy
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from forecast.loop import health
from forecast.loop.cards import card, write_cards
from forecast.loop.leaderboard import champions, promoted, render
from forecast.loop.worker import propose

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
SINCE = NOW - timedelta(hours=6)
MISSING = object()
JUNK = ("text", True, ["x"], None, MISSING)


def _res(cfg: dict, i: str, tier: str, score: float, seed: int, hours_ago: float, model: dict | None = None,
         train: dict | None = None, **job) -> dict:
    """A finished result with every field a real one has (``run_job``), small numbers."""
    job = {"id": i, "tier": tier, "kind": "distill" if job.get("teacher") else "train", "seed": seed,
           "origin": "planner", "note": "a note", "attempts": 1, "worker": "w1",
           **({"model": dict(model)} if model else {}), **({"train": dict(train)} if train else {}), **job}
    ret, vol = score - 0.002, score + 0.002
    val = {"ret_model": 0.30 * (1 - ret), "ret_baseline": 0.30, "vol_model": 0.18 * (1 - vol), "vol_baseline": 0.18}
    return {"id": i, "status": "ok", "fits_tier": True, "tier": tier, "kind": job["kind"], "eval_version": 3,
            "config": "loop", "worker": "w1", "finished": (NOW - timedelta(hours=hours_ago)).isoformat(),
            "data_hash": "aaaa", "symbols": 539, "universe": {"requested": 539}, "git": "abc1234",
            "gpu": "NVIDIA GeForce RTX 5070 Ti", "device": "cuda", "horizons": [1, 5, 20],
            "score": score, "skill_ret": ret, "skill_vol": vol,
            "dm": {"all": [-2.5, 0.012], "ret": [-1.5, 0.12], "vol": [-2.8, 0.006]},
            "pinball": {**val, "ret_gbdt": 0.30, "vol_gbdt": 0.18, "ret_unconditional": 0.31, "vol_har": 0.19},
            "ret_baseline": "gbdt", "vol_baseline": "gbdt", "rank_ic_h1": 0.011,
            "coverage_80": [[0.80, 0.80], [0.79, 0.79], [0.80, 0.80]],
            "folds": [{"n_train": 1000, "n_val": n, "epochs": 5, "best_epoch": 3.0, "es_pinball": 0.23,
                       "seconds": 60.0, "val": dict(val)} for n in (100, 300)],
            "params": 19454, "nonzero_params": 10062, "onnx_bytes": 94309, "onnx_max_abs_diff": 3e-7,
            "cpu_ms_per_forecast": 0.112, "peak_vram_gb": 0.652, "minutes": 4.8,
            "minutes_by_phase": {"train": 4.4}, "job": job,
            "model": {**cfg["tiers"][tier]["model"], **(model or {})},
            "train": {**cfg["train"], **(train or {})}}


def _set(cfg: dict) -> list[dict]:
    """Three mid seeds (the best is the nano teacher), two nano recipes of three seeds, a prune round and
    its control on two parents of the better recipe, a failed result, an int8 and an ensemble measurement,
    and one large run: a champion whose tier has no holder, which the worker therefore mutates itself."""
    out = [_res(cfg, f"m{k}", "mid", s, 10 + k, 40 - k) for k, s in enumerate((0.020, 0.021, 0.022), 1)]
    out += [_res(cfg, f"a{k}", "nano", s, 10 + k, 30 - k, train={"lr": 0.003}, teacher="m3")
            for k, s in enumerate((0.030, 0.032, 0.037), 1)]
    out += [_res(cfg, f"b{k}", "nano", s, 10 + k, 26 - k, model={"d_model": 32}, train={"lr": 0.003}, teacher="m3")
            for k, s in enumerate((0.050, 0.052, 0.054), 1)]
    fine = {"lr": 0.0003, "max_epochs": 15}
    for k, (parent, s, sp) in enumerate((("b3", 0.058, 0.3), ("b3", 0.059, 0.3), ("b2", 0.055, 0.3), ("b2", 0.056, 0.3),
                                         ("b3", 0.055, None), ("b3", 0.056, None), ("b2", 0.053, None),
                                         ("b2", 0.054, None)), 1):
        extra = {} if sp is None else {"sparsity": sp}
        out.append(_res(cfg, f"p{k}", "nano", s, 20 + k, 20 - k, model={"d_model": 32}, train=fine, teacher="m3",
                        init_from=parent, kind="prune", origin="worker", **extra))
    out.append({"id": "e1", "status": "error", "eval_version": 3, "tier": "nano", "worker": "w1",
                "finished": (NOW - timedelta(hours=9)).isoformat(), "error": "ValueError: no bars",
                "job": {"id": "e1", "tier": "nano", "seed": 3}})
    out.append({**_res(cfg, "q1", "nano", 0.0535, 1, 8), "status": "measured",
                "job": {"id": "q1", "tier": "nano", "quantize": "b3"},
                "quantize": {"parent": "b3", "method": "static",
                             "float": {"score": 0.054, "onnx_bytes": 94309, "cpu_ms_per_forecast": 0.112},
                             "change": {"score": -0.0005, "ret_loss": 0.001, "vol_loss": 0.001}}})
    out.append({**_res(cfg, "x1", "nano", 0.056, 1, 7), "status": "measured",
                "job": {"id": "x1", "tier": "nano", "ensemble": ["b2", "b3"]},
                "ensemble": {"members": [{"id": "b2", "score": 0.052, "recorded_score": 0.052},
                                         {"id": "b3", "score": 0.054, "recorded_score": 0.054}],
                             "mean_member": {"score": 0.053}, "change": {"score": 0.003}, "vs_best": {"score": 0.002}}})
    out.append(_res(cfg, "l1", "large", 0.010, 11, 6))
    # Two failed seeds of the same job: the configuration has had its three tries (``worker.propose``
    # counts failures), so the worker stops re-running it and mutates the champion run as it is.
    out += [{"id": f"l{k}", "status": "error", "eval_version": 3, "tier": "large", "worker": "w1",
             "finished": (NOW - timedelta(hours=6 - k)).isoformat(), "error": "RuntimeError: out of memory",
             "job": {"id": f"l{k}", "tier": "large", "kind": "train", "seed": 10 + k}} for k in (2, 3)]
    return out


def _repo(tmp_path: Path, cfg: dict) -> Path:
    for d in ("configs", "results", "loop/workers", "jobs/queued", "jobs/running", "models/m3", "models/b2", "models/b3"):
        (tmp_path / d).mkdir(parents=True)
    for i in ("m3", "b2", "b3"):
        (tmp_path / "models" / i / "fold0.pt").touch()
    (tmp_path / "configs" / "loop.yaml").write_text(yaml.safe_dump(cfg))
    queued = [{"id": "again", "tier": "nano", "kind": "distill", "teacher": "m3", "train": {"lr": 0.003}, "seed": 11},
              {"id": "next", "tier": "nano", "kind": "prune", "init_from": "b3", "teacher": "m3", "sparsity": 0.5,
               "seed": 5}]
    for j in queued:
        (tmp_path / "jobs" / "queued" / f"{j['id']}.yaml").write_text(yaml.safe_dump(j))
    (tmp_path / "jobs" / "running" / "r9.yaml").write_text(yaml.safe_dump({"id": "r9", "tier": "nano", "worker": "w1"}))
    return tmp_path


def _mutations(victim: dict):
    """(where, the victim with that one field replaced) for every field and every kind of junk."""
    for part in (None, "job", "model", "train", "dm"):
        for key in list(victim if part is None else victim[part]):
            for junk in JUNK:
                r = copy.deepcopy(victim)
                at = r if part is None else r[part]
                if junk is MISSING:
                    del at[key]
                else:
                    at[key] = junk
                yield f"{part or 'top'}.{key} = {'(missing)' if junk is MISSING else json.dumps(junk)}", r


def _findings(repo: Path, results: list[dict]) -> list[str]:
    versions = {"loop": 3}
    out, _ = health.check_failures(results, "loop", 3)
    out += health.check_same_basis(results, "loop", 3)
    out += health.check_fold_sums(results, "loop", 3)
    out += health.check_ensembles(results, "loop", 3)
    out += health.check_running(repo, results, NOW, lambda p, r: NOW - timedelta(hours=0.2))
    out += health.check_queued(repo, results, versions)
    out += health.check_repeats(repo, results, versions)
    return out


def _is_subsequence(part: list[str], whole: list[str]) -> bool:
    it = iter(whole)
    return all(line in it for line in part)


def test_one_malformed_field_of_one_result_stops_nothing_and_changes_nothing_about_the_others(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "loop.yaml").read_text())
    cfg["search"]["tracks"] = {}
    repo = _repo(tmp_path / "repo", cfg)
    cards = tmp_path / "cards"
    tiers = ["nano", "mid"]
    others = _set(cfg)
    # The bystander: one mid run of a shape nobody else has, below every other mid run, finished before
    # ``SINCE``. It is no champion, no holder's run, no parent, no teacher and no member.
    bystander = _res(cfg, "v1", "mid", 0.001, 77, 50, model={"d_model": 96})
    good = others + [bystander]
    assert {t: r["id"] for t, r in champions(good, 3).items()} == {"nano": "p2", "mid": "m3", "large": "l1"}
    assert {t: h["best"]["id"] for t, h in promoted(good, 3).items()} == {"nano": "b3", "mid": "m3"}
    base_champs = champions(others, 3)
    base_held = promoted(others, 3)
    base_board = render(others, 3, since=SINCE).split("\n")[3:]   # below the head line, which counts files
    base_card = card(others[8], others, cfg["eval"])
    base_finds = _findings(repo, others)
    assert others[8]["id"] == "b3" and any("e1" in f for f in base_finds) and any("again.yaml repeats" in f for f in base_finds)
    base_jobs = [[propose(cfg, rs, tiers, random.Random(k), repo) for rs in (others, good)] for k in range(2)]

    n = 0
    for where, bad in _mutations(bystander):
        mixed = others + [bad]
        n += 1
        assert {t: r for t, r in champions(mixed, 3).items() if r is not bad} == base_champs, where
        assert {t: r for t, r in champions(mixed).items() if r is not bad} == champions(others), where
        assert promoted(mixed, 3) == base_held, where
        board = render(mixed, 3, since=SINCE).split("\n")[3:]
        assert _is_subsequence(base_board, board) and len(board) <= len(base_board) + 1, where
        assert card(others[8], mixed, cfg["eval"]) == base_card, where
        assert isinstance(card(bad, mixed, cfg["eval"]), str), where
        assert {p.name for p in write_cards(mixed, cfg["eval"], cards)} >= {"p2.md", "m3.md"}, where
        assert set(base_finds) <= set(_findings(repo, mixed)), where
        for k in range(2):
            assert propose(cfg, mixed, tiers, random.Random(k), repo) in base_jobs[k], where
    assert n > 300

    # The nano champion (a prune, with a teacher) and the nano holder's best run (parent of the prunes,
    # of the int8 measurement and of an ensemble member): what is said about nano may change, so here
    # nothing may raise, the mid tier stays as it is, and the worker still gets a job it can run. The
    # large run is its tier's only one: champion without a holder, so the worker starts from the run itself.
    for name in ("p2", "b3", "l1"):
        at = next(k for k, r in enumerate(good) if r["id"] == name)
        for where, bad in _mutations(good[at]):
            where = f"{name}: {where}"
            mixed = good[:at] + [bad] + good[at + 1:]
            assert champions(mixed, 3).get("mid") is base_champs["mid"], where
            assert isinstance(champions(mixed), dict), where
            assert promoted(mixed, 3).get("mid") == base_held["mid"], where
            assert "## Top mid runs" in render(mixed, 3, since=SINCE), where
            assert isinstance(card(bad, mixed, cfg["eval"]), str), where
            assert "m3.md" in {p.name for p in write_cards(mixed, cfg["eval"], cards)}, where
            assert any("e1" in f for f in _findings(repo, mixed)), where
            for k in range(2):
                for serves in (tiers, ["large"]):
                    job = propose(cfg, mixed, serves, random.Random(k), repo)
                    assert job["tier"] in serves and isinstance(job.get("model", {}), dict), where
