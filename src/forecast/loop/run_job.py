"""Run one job end to end and return its result record.

A job is a small dict (see jobs/README.md). Every job is evaluated on the same purged walk-forward
folds, against baselines fitted on the same folds, and never sees the final holdout.

``score`` = mean of return skill and volatility skill, each 1 - model pinball / pinball of the BEST
baseline for that target (lowest mean validation loss; the result names it in ``ret_baseline`` /
``vol_baseline`` and carries every candidate's loss in ``pinball``). Candidates since ``eval.version`` 3 /
``minute-3``: returns = unconditional, volatility-scaled (HAR, intraday also HAR with time of day),
LightGBM; volatility = unconditional, HAR, (HAR with time of day), LightGBM. Up to version 2 returns were
scored against the unconditional quantiles only and LightGBM was not a candidate.

  python -m forecast.loop.run_job jobs/queued/<id>.yaml
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from forecast.data.sources import load_bars, resolve_symbols
from forecast.evaluation import metrics as M
from forecast.evaluation.splits import holdout_start, walk_forward
from forecast.features.build import CHANNELS, TAB, TAB_TOD, Dataset, build
from forecast.models import gbdt
from forecast.models.baselines import HarScaledReturn, HarTodScaledReturn, Unconditional
from forecast.models.patchnet import PatchNet, n_params
from forecast.serving.export import export_onnx
from forecast.training.compress import magnitude_masks, nonzero_params
from forecast.training.trainer import fit, predict
from forecast.utils.common import DAY, REPO, device_info, git_sha, interval_seconds, seed_everything
from forecast.utils.gpuload import GpuLoad
from forecast.utils.gpuload import summary as gpu_summary

# Where a job's wall-clock minutes go (``minutes_by_phase`` in the result): ``data`` = bars, features,
# folds and slicing them; ``teacher`` = the teacher's forecasts for a distil job; ``train`` = ``fit``
# including its early-stopping checks; ``score`` = baselines, validation forecasts, metrics and DM
# tests; ``export`` = saving checkpoints, the ONNX file and the CPU latency measurement.
PHASES = ("data", "teacher", "train", "score", "export")


class _Clock:
    """Splits wall-clock time into phases: ``end(name)`` books everything since the last call."""

    def __init__(self, start: float):
        self.t, self.seconds = start, dict.fromkeys(PHASES, 0.0)

    def end(self, name: str) -> None:
        now = time.time()
        self.seconds[name] += now - self.t
        self.t = now

    def minutes(self) -> dict:
        return {k: round(v / 60, 2) for k, v in self.seconds.items()}


def load_cfg(repo: Path = REPO, name: str = "loop") -> dict:
    """``configs/<name>.yaml``. ``loop`` is the daily track every worker runs by default; a job picks
    another track with ``config: <name>`` (``loop_minute``). The name comes from a job file, so it may
    only be a plain file stem: nothing outside ``configs/`` can be named."""
    if not re.fullmatch(r"[a-z0-9_]{1,40}", str(name)):
        raise ValueError(f"not a config name: {name!r}")
    return yaml.safe_load((repo / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def job_cfg(job: dict, repo: Path = REPO) -> dict:
    """The config a job runs under. Tracks never compete: each config has its own ``eval.version``
    (a test keeps them distinct), and champions, proposals and leaderboards are per version."""
    return load_cfg(repo, job.get("config") or "loop")


def artifact_dir(run_id: str, repo: Path = REPO) -> Path | None:
    """Where a finished run's checkpoints live: committed champions first, then this machine's cache."""
    for base in (repo / "models", repo / "artifacts"):
        if (base / run_id / "fold0.pt").exists():
            return base / run_id
    return None


def load_model(path: Path) -> PatchNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = PatchNet(**ck["cfg"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return m


def save_model(model: PatchNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"cfg": model.cfg, "state": state}, path)


def _same_inputs(model: PatchNet, n_tab: int, run_id: str) -> PatchNet:
    """A parent or teacher from before a track gained side inputs (minute-1 has no time of day) cannot be
    fed this track's rows: say so instead of failing inside a matrix product."""
    if model.cfg["n_tab"] != n_tab:
        raise ValueError(f"{run_id} was trained on {model.cfg['n_tab']} side inputs, this track has {n_tab}")
    return model


def _slice(ds: Dataset, idx: np.ndarray) -> dict:
    return {"X": ds.X.subset(idx), "tab": ds.tab[idx], "y": ds.y[idx]}


def bar_seconds(data_cfg: dict) -> int | None:
    """Bar length for intraday data, None for daily bars (the Alpaca source is minute bars)."""
    default = "1m" if data_cfg.get("source") == "alpaca" else "1d"
    sec = interval_seconds(str(data_cfg.get("interval", default)))
    return sec if sec < DAY else None


def prepare(cfg: dict, lookback: int) -> tuple[Dataset, list, str]:
    bars = load_bars(cfg["data"])
    closes = bars["close"].to_numpy()
    dhash = hashlib.sha256(f"{bars.height}|{bars['t'].max()}|{closes.sum():.6f}".encode()).hexdigest()[:12]
    ut = np.unique(bars["t"].dt.epoch("s").to_numpy())
    hs = holdout_start(ut, cfg["eval"]["holdout_frac"])
    max_lb = int(cfg["task"]["max_lookback"])
    if lookback > max_lb:
        raise ValueError(f"lookback {lookback} exceeds task.max_lookback {max_lb}")
    ds = build(bars, cfg["task"]["horizons"], lookback, cfg["data"].get("benchmark", "SPY"),
               max_t_end=hs, first_index=max_lb - 1, bar_seconds=bar_seconds(cfg["data"]),
               cross_section_inputs=bool((cfg.get("features") or {}).get("cross_section")),
               sector=bool((cfg.get("features") or {}).get("sector")))
    ev = cfg["eval"]
    folds = walk_forward(ds.t, ds.t_end, ev["n_folds"], ev["val_frac"], ev["embargo_bars"], ev["es_frac"])
    if not folds:
        raise ValueError("no folds: not enough history")
    return ds, folds, dhash


def run_job(job: dict, cfg: dict | None = None, repo: Path = REPO, device: str | None = None) -> dict:
    t0 = time.time()
    clock = _Clock(t0)
    cfg = cfg or job_cfg(job, repo)
    info = device_info()
    device = device or info["device"]
    res: dict = {"id": job["id"], "kind": job.get("kind", "train"), "tier": job["tier"], "job": job,
                 "config": job.get("config") or "loop", "git": git_sha(repo), "gpu": info["gpu"],
                 "eval_version": cfg["eval"].get("version", 1), "device": device, "status": "error"}
    try:
        seed_everything(int(job.get("seed", 1337)))
        tier = cfg["tiers"][job["tier"]]
        mcfg = {**tier["model"], **(job.get("model") or {})}
        tcfg = {**cfg["train"], **(job.get("train") or {})}
        Q = list(cfg["task"]["quantiles"])
        teacher_dir = init_dir = None
        lookback = int(mcfg["lookback"])
        if job.get("teacher"):
            teacher_dir = artifact_dir(job["teacher"], repo)
            if teacher_dir is None:
                raise FileNotFoundError(f"teacher artifacts for {job['teacher']} not on this machine")
            lookback = max(lookback, load_model(teacher_dir / "fold0.pt").lookback)
        if job.get("init_from"):
            init_dir = artifact_dir(job["init_from"], repo)
            if init_dir is None:
                raise FileNotFoundError(f"parent artifacts for {job['init_from']} not on this machine")
            # The model that is pruned / finetuned is the parent, so its shape (not the tier preset) is
            # what this job trains and reports, and its lookback is what the windows must be built at.
            # Until 2026-11-26 the windows used the preset's lookback: a 256-bar nano champion was
            # finetuned and scored on 64-bar windows, and every prune result recorded the preset shape.
            parent = load_model(init_dir / "fold0.pt").cfg
            mcfg = {k: parent.get(k, v) for k, v in mcfg.items()}
            lookback = max(lookback, int(mcfg["lookback"])) if teacher_dir else int(mcfg["lookback"])
        # How many symbols were asked for (``symbols`` further down is how many had usable history) and
        # the config's caveat about how the universe was chosen, so every result carries it.
        res["universe"] = {"requested": len(resolve_symbols(cfg["data"])),
                           "note": cfg["data"].get("universe_note")}
        ds, folds, dhash = prepare(cfg, lookback)
        n_tab = ds.tab.shape[1]
        # Intraday tracks have a clock: one more volatility baseline, HAR with a time-of-day level.
        tod_col = ds.tab_names.index(TAB_TOD[0]) if TAB_TOD[0] in ds.tab_names else None
        out_dir = repo / "artifacts" / job["id"]
        if out_dir.exists():
            shutil.rmtree(out_dir)
        budget = float(job.get("max_minutes", tier["max_minutes"])) * 60.0
        per_fold = budget / len(folds)
        # The LightGBM quantile baseline on tabular features (``models/gbdt.py``), fitted once per machine
        # and track in a child process and cached. Since ``eval.version`` 3 / ``minute-3`` it is one of
        # the baselines the score is measured against (``baselines.gbdt`` in the track's config), so a
        # job that cannot have it stops here, before any training: a score against the easier baselines
        # alone would sit on the same board as the others and look about ten times better.
        gb_losses, gb_info = None, None
        if (cfg.get("baselines") or {}).get("gbdt"):
            clock.end("data")
            gb_losses, gb_info = gbdt.baseline_losses(ds, folds, Q, dhash, repo)
            _need_gbdt(gb_losses, gb_info, ds, folds)
            clock.end("score")
        L_model, L_unc, L_har, L_tod, T_all, cov, ics, stats = [], [], [], [], [], [], [], []
        model = None
        load_source = None
        for k, f in enumerate(folds):
            tr, es, va = _slice(ds, f.train), _slice(ds, f.es), _slice(ds, f.val)
            fit_all = {key: np.concatenate([tr[key], es[key]]) for key in ("tab", "y")}  # baselines ignore X
            clock.end("data")
            unc, har = Unconditional(Q), HarScaledReturn(Q, len(TAB))
            unc.fit(fit_all)
            har.fit(fit_all)
            clock.end("score")
            if init_dir is not None:
                model = _same_inputs(load_model(init_dir / f"fold{k}.pt"), n_tab, job["init_from"])
            else:
                model = PatchNet(len(CHANNELS), n_tab, len(ds.horizons), len(Q), **mcfg)
            teacher_pred = None
            if teacher_dir is not None:
                teacher = _same_inputs(load_model(teacher_dir / f"fold{k}.pt"), n_tab, job["teacher"]).to(device)
                teacher_pred = predict(teacher, tr["X"], tr["tab"], device)
                del teacher
            clock.end("teacher")
            masks = None
            if job.get("sparsity"):
                masks = magnitude_masks(model.to(device), float(job["sparsity"]))
            # GPU utilisation while this fold trains (a measurement only: absent on CPU or when the
            # machine offers no way to read it, and never a reason for the job to fail).
            with GpuLoad(device) as load:
                st = fit(model, tr, es, tcfg, Q, device, teacher_pred=teacher_pred, masks=masks,
                         deadline=time.time() + per_fold)
            st = {**st, **load.stats()}
            load_source = load.source or load_source
            clock.end("train")
            pv = predict(model, va["X"], va["tab"], device)
            L_model.append(M.pinball_rows(va["y"], pv, Q))
            L_unc.append(M.pinball_rows(va["y"], unc.predict(va["X"], va["tab"]), Q))
            L_har.append(M.pinball_rows(va["y"], har.predict(va["X"], va["tab"]), Q))
            if tod_col is not None:
                hod = HarTodScaledReturn(Q, tod_col, n_har=len(TAB))
                hod.fit(fit_all)
                L_tod.append(M.pinball_rows(va["y"], hod.predict(va["X"], va["tab"]), Q))
            T_all.append(ds.t[f.val])
            cov.append(M.coverage(va["y"], pv))
            ics.append(M.rank_ic(va["y"][:, 0, 0], pv[:, 0, 0, len(Q) // 2], ds.t[f.val]))
            stats.append({**st, "n_train": int(len(f.train)), "n_val": int(len(f.val))})
            clock.end("score")
            save_model(model, out_dir / f"fold{k}.pt")
            clock.end("export")
        lm, lu, lh, tt = (np.concatenate(a) for a in (L_model, L_unc, L_har, T_all))
        # Each target is scored against the best baseline there is: the one with the lowest mean loss on
        # the validation folds. ``classic`` = the baselines without LightGBM, as scored up to version 2
        # (unconditional returns, best of unconditional / HAR / HAR with time of day for volatility).
        vol_bases = {"vol_unconditional": lu[..., 1], "vol_har": lh[..., 1]}
        ret_bases = {"ret_unconditional": lu[..., 0], "ret_har_scaled": lh[..., 0]}
        if L_tod:
            vol_bases["vol_har_tod"] = np.concatenate(L_tod)[..., 1]
            ret_bases["ret_har_tod_scaled"] = np.concatenate(L_tod)[..., 0]
        vol_classic = _best(vol_bases, "vol_har")
        classic = np.stack([lu[..., 0], vol_bases[vol_classic]], axis=-1)
        # Return skill against the best return baseline without LightGBM (``ret_fair``, kept from version
        # 2, where the scored return baseline was the unconditional one and this was a side reading).
        ret_fair_best = _best(ret_bases, "ret_unconditional")
        ret_fair_bases = dict(ret_bases)
        if gb_losses is not None:
            lg = np.concatenate(gb_losses)
            ret_bases["ret_gbdt"], vol_bases["vol_gbdt"] = lg[..., 0], lg[..., 1]
        ret_best, vol_best = _best(ret_bases, "ret_unconditional"), _best(vol_bases, "vol_har")
        ret_m, ret_b = lm[..., 0].mean(), ret_bases[ret_best].mean()
        vol_m, vol_b = lm[..., 1].mean(), vol_bases[vol_best].mean()
        if not np.isfinite([ret_m, ret_b, vol_m, vol_b]).all():
            # A diverged model is a failed run, not a score (a NaN score could never be beaten or ranked).
            raise FloatingPointError(f"non-finite loss (ret {ret_m}, vol {vol_m}): the model diverged")
        best_base = np.stack([ret_bases[ret_best], vol_bases[vol_best]], axis=-1)
        # Newey-West lag in forecast timestamps: labels overlap for max(horizons) - 1 bars. A config may
        # ask for more (minute bars: a whole session, since losses within one day move together).
        hmax = int(cfg["eval"].get("dm_lag", max(ds.horizons)))
        dm_all = M.diebold_mariano(lm.mean((1, 2)), best_base.mean((1, 2)), tt, lag=hmax)
        dm_ret = M.diebold_mariano(lm[..., 0].mean(1), best_base[..., 0].mean(1), tt, lag=hmax)
        dm_vol = M.diebold_mariano(lm[..., 1].mean(1), best_base[..., 1].mean(1), tt, lag=hmax)
        ret_fair = _ret_fair(ret_m, ret_fair_bases, ret_fair_best, lm[..., 0].mean(1), tt, hmax)
        gb = _gbdt_record(gb_losses, gb_info, lm, classic, tt, hmax)
        clock.end("score")
        onnx = export_onnx(model, out_dir / "model.onnx", n_tab)
        model.to("cpu")
        peak = max(s["peak_vram_gb"] for s in stats)
        res.update({
            "status": "ok", "model": mcfg, "train": tcfg, "data_hash": dhash,
            "symbols": len(ds.symbols), "horizons": ds.horizons, "folds": stats,
            "pinball": {"ret_model": float(ret_m), "ret_baseline": float(ret_b),
                        "vol_model": float(vol_m), "vol_baseline": float(vol_b),
                        **{name: float(loss.mean()) for name, loss in sorted(vol_bases.items())},
                        **{name: float(loss.mean()) for name, loss in sorted(ret_bases.items())
                           if np.isfinite(loss.mean())}},
            "ret_baseline": ret_best.removeprefix("ret_"), "vol_baseline": vol_best.removeprefix("vol_"),
            "tab": list(ds.tab_names),
            "skill_ret": float(1 - ret_m / ret_b), "skill_vol": float(1 - vol_m / vol_b),
            "score": float(0.5 * (1 - ret_m / ret_b) + 0.5 * (1 - vol_m / vol_b)),
            "dm": {"all": dm_all, "ret": dm_ret, "vol": dm_vol},
            "coverage_80": np.mean(cov, axis=0).round(4).tolist(),
            "rank_ic_h1": float(np.mean(ics)),
            **({"ret_fair": ret_fair} if ret_fair else {}),
            **({"gbdt": gb} if gb else {}),
            "params": n_params(model), "nonzero_params": nonzero_params(model),
            "peak_vram_gb": peak, **onnx,
        })
        res["fits_tier"] = fits_tier(res, tier)
        gpu_util = gpu_summary(stats, load_source)
        if gpu_util:
            res["gpu_util"] = gpu_util
        clock.end("export")
        res["minutes_by_phase"] = clock.minutes()
    except Exception as e:  # a failed job is a result too; the worker must keep going
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-2000:]
    res["minutes"] = round((time.time() - t0) / 60, 2)
    return res


def _best(bases: dict, prefer: str) -> str:
    """The baseline with the lowest mean loss; one whose loss is not finite cannot win, and ``prefer``
    wins a tie."""
    finite = {k: v.mean() for k, v in bases.items() if np.isfinite(v.mean())} or {prefer: np.inf}
    return min(finite, key=lambda name: (finite[name], name != prefer, name))


def _need_gbdt(losses: list | None, info: dict | None, ds: Dataset, folds: list) -> None:
    """Raise unless the LightGBM baseline's losses are there for every validation row of every fold.
    Called before training: where the baseline is part of the score, a run without it has no score."""
    why = None
    if losses is None:
        why = str((info or {}).get("error") or "no losses")
    elif len(losses) != len(folds) or any(
            a.shape != (len(f.val), len(ds.horizons), 2) or not np.isfinite(a).all()
            for a, f in zip(losses, folds, strict=False)):
        why = "its losses do not match the validation rows or are not finite"
    if why:
        raise RuntimeError("the LightGBM baseline is part of the score (baselines.gbdt) and could not be had on "
                           f"this machine: {why[:300]}")


def _ret_fair(ret_m: float, ret_bases: dict, best: str, model_loss: np.ndarray, t: np.ndarray, lag: int) -> dict | None:
    """Return skill against the best return baseline other than LightGBM, the volatility-scaled ones
    included, with its DM test. A side reading: None rather than a failed job if it is not finite."""
    base = ret_bases[best]
    if not np.isfinite(base.mean()) or base.mean() <= 0:
        return None
    return {"baseline": best.removeprefix("ret_"), "skill": float(1 - ret_m / base.mean()),
            "dm": M.diebold_mariano(model_loss, base.mean(1), t, lag=lag)}


def _gbdt_record(losses: list | None, info: dict | None, lm: np.ndarray, best_base: np.ndarray,
                 t: np.ndarray, lag: int) -> dict | None:
    """The ``gbdt`` block of a result: the LightGBM baseline's losses, the model's skill against it per
    target with DM tests, and how far it is ahead of the baselines scored up to version 2
    (``over_baseline``, against unconditional returns and the best classic volatility baseline; positive
    = LightGBM is the harder one). ``best_base`` is that pair. Never raises."""
    if info is None:
        return None
    if losses is None:
        return info
    try:
        lg = np.concatenate(losses)
        if lg.shape != lm.shape or not np.isfinite(lg).all():
            return {**info, "error": f"losses {lg.shape} do not match the model's {lm.shape} or are not finite"}
        # The same means as the score uses (a float32 mean over two axes at once differs in the 6th digit).
        (ret_m, vol_m), (ret_g, vol_g), (ret_b, vol_b) = ((a[..., 0].mean(), a[..., 1].mean()) for a in (lm, lg, best_base))
        return {**info, "ret": float(ret_g), "vol": float(vol_g),
                "skill_ret": float(1 - ret_m / ret_g), "skill_vol": float(1 - vol_m / vol_g),
                "dm_ret": M.diebold_mariano(lm[..., 0].mean(1), lg[..., 0].mean(1), t, lag=lag),
                "dm_vol": M.diebold_mariano(lm[..., 1].mean(1), lg[..., 1].mean(1), t, lag=lag),
                "over_baseline": {"ret": float(1 - ret_g / ret_b), "vol": float(1 - vol_g / vol_b)}}
    except Exception as e:
        return {**info, "error": f"{type(e).__name__}: {e}"[:300]}


def fits_tier(res: dict, tier: dict) -> bool:
    return (res["params"] <= tier.get("max_params", 10**12)
            and res["onnx_bytes"] <= tier.get("max_onnx_bytes", 10**12)
            and res["cpu_ms_per_forecast"] <= tier.get("max_cpu_ms", 10**9)
            and res["peak_vram_gb"] <= tier.get("max_train_vram_gb", 10**9))


if __name__ == "__main__":
    job = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = run_job(job)
    print(yaml.safe_dump({k: v for k, v in out.items() if k not in ("job", "traceback")}, sort_keys=False))
    sys.exit(0 if out["status"] == "ok" else 1)
