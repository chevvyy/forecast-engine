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
import json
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
from forecast.models.patchnet import PatchNet, n_heads, n_params
from forecast.serving import quantize as Q8
from forecast.serving.export import export_onnx
from forecast.training.compress import magnitude_masks, narrow, nonzero_params
from forecast.training.trainer import fit, predict, predict_batch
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
        init_dir = None
        # ``teacher`` is one run id, or a list of them (ADR-0012): the student then learns from the mean
        # of the teachers' fold-k forecasts. ``teacher_dirs`` holds (id, checkpoint folder) for either.
        teacher_dirs: list[tuple[str, Path]] = []
        teacher_set = None
        lookback = int(mcfg["lookback"])
        if isinstance(job.get("teacher"), list):
            teacher_set = _members(job["teacher"], res["eval_version"], repo, what="teacher")
            teacher_dirs = [(i, d) for i, d, _ in teacher_set]
        elif job.get("teacher"):
            one = artifact_dir(job["teacher"], repo)
            if one is None:
                raise FileNotFoundError(f"teacher artifacts for {job['teacher']} not on this machine")
            teacher_dirs = [(job["teacher"], one)]
        for _, d in teacher_dirs:
            lookback = max(lookback, load_model(d / "fold0.pt").lookback)
        if job.get("init_from"):
            init_dir = artifact_dir(job["init_from"], repo)
            if init_dir is None:
                raise FileNotFoundError(f"parent artifacts for {job['init_from']} not on this machine")
            # The model that is pruned / finetuned is the parent, so its shape (not the tier preset) is
            # what this job trains and reports, and its lookback is what the windows must be built at.
            # Until 2026-11-26 the windows used the preset's lookback: a 256-bar nano champion was
            # finetuned and scored on 64-bar windows, and every prune result recorded the preset shape.
            parent = load_model(init_dir / "fold0.pt").cfg
            mcfg = {k: parent.get(k, v) for k, v in mcfg.items() if k != "heads"}
            if parent.get("heads"):   # an attention parent stays one, whatever the job's ``model`` says
                mcfg["heads"] = parent["heads"]
            lookback = max(lookback, int(mcfg["lookback"])) if teacher_dirs else int(mcfg["lookback"])
        # ``width`` = structured pruning (``compress.narrow``): each fold model of the parent is cut down to
        # ``d_model = width`` by removing whole channels, then finetuned like any prune job. The run is
        # an ordinary dense model of that width, and that is the shape it reports.
        width = job.get("width")
        if not n_heads(mcfg):
            mcfg.pop("heads", None)   # ``heads: 0`` is the convolution model and is recorded as one
        elif width is not None:
            raise ValueError("width (structured pruning) is written for convolution blocks only, and this "
                             "model has attention blocks (heads)")
        if width is not None:
            if init_dir is None or job.get("sparsity") or job.get("quantize"):
                raise ValueError("width needs init_from and takes no sparsity or quantize: it removes whole "
                                 "channels of a finished run, then finetunes")
            if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width < int(mcfg["d_model"]):
                raise ValueError(f"width must be a whole number below the parent's d_model "
                                 f"({mcfg['d_model']}), not {width!r}")
            mcfg["d_model"] = width
        # A ``quantize`` job trains nothing: it measures the int8 version of a finished run's fold models
        # on the same validation rows, against the same baselines (``_int8_fold``). Its result has
        # ``status: measured``, so it is never a champion, a holder, a parent or a teacher.
        quant = job.get("quantize")
        if quant:
            if quant not in Q8.METHODS:
                raise ValueError(f"quantize: {quant!r} is not one of {Q8.METHODS}")
            if init_dir is None or job.get("teacher") or job.get("sparsity"):
                raise ValueError("a quantize job needs init_from and takes no teacher or sparsity: it measures, it does not train")
        # An ``ensemble`` job trains nothing either: fold by fold it averages the quantile forecasts of
        # several finished runs' fold models and scores the average on the same validation rows
        # (``_members``, ``_ensemble_record``). ``status: measured`` again.
        members = None
        if job.get("ensemble") is not None:
            if job.get("teacher") or job.get("init_from") or job.get("sparsity") or width is not None or quant:
                raise ValueError("an ensemble job takes no teacher, init_from, sparsity, width or quantize: it "
                                 "averages finished runs, it does not train")
            members = _members(job["ensemble"], res["eval_version"], repo)
            shapes = [load_model(d / "fold0.pt").cfg for _, d, _ in members]
            lookback = max(int(c["lookback"]) for c in shapes)   # each model reads the last bars it needs
            mcfg = {k: shapes[0].get(k, v) for k, v in mcfg.items() if k != "heads"}
            if shapes[0].get("heads"):
                mcfg["heads"] = shapes[0]["heads"]
        # How many symbols were asked for (``symbols`` further down is how many had usable history) and
        # the config's caveat about how the universe was chosen, so every result carries it.
        res["universe"] = {"requested": len(resolve_symbols(cfg["data"])),
                           "note": cfg["data"].get("universe_note")}
        ds, folds, dhash = prepare(cfg, lookback)
        n_tab = ds.tab.shape[1]
        if members:
            _same_rows(members, dhash, len(folds))
        if teacher_set:
            _same_rows(teacher_set, dhash, len(folds), what="teacher")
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
        L_float, q8 = [], []
        L_members: list[list] = [[] for _ in members or []]
        last_models: list[PatchNet] = []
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
            if members:
                pass
            elif init_dir is not None:
                model = _same_inputs(load_model(init_dir / f"fold{k}.pt"), n_tab, job["init_from"])
                if width is not None:
                    model = narrow(model, width)
            else:
                model = PatchNet(len(CHANNELS), n_tab, len(ds.horizons), len(Q), **mcfg)
            teacher_pred = None
            for tid, tdir in teacher_dirs:
                teacher = _same_inputs(load_model(tdir / f"fold{k}.pt"), n_tab, tid).to(device)
                p = predict(teacher, tr["X"], tr["tab"], device)
                del teacher
                if len(teacher_dirs) == 1:
                    teacher_pred = p           # one teacher: its forecasts as they are (as before 2026-12-01)
                else:                          # several: the mean of their quantiles, summed in float64
                    teacher_pred = p.astype(np.float64) if teacher_pred is None else teacher_pred + p
            if len(teacher_dirs) > 1:
                teacher_pred = (teacher_pred / len(teacher_dirs)).astype(np.float32)
            clock.end("teacher")
            if members:
                t_fold = time.time()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                last_models, preds = [], []
                for i, (mid, mdir, _) in enumerate(members):
                    model = _same_inputs(load_model(mdir / f"fold{k}.pt"), n_tab, mid).to(device)
                    preds.append(predict(model, va["X"], va["tab"], device))
                    L_members[i].append(M.pinball_rows(va["y"], preds[-1], Q))
                    last_models.append(model.to("cpu"))
                # The ensemble's forecast: the mean of the members' quantiles, quantile by quantile.
                pv = np.mean(preds, axis=0, dtype=np.float64).astype(np.float32)
                st = {"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if device == "cuda" else 0.0,
                      "seconds": round(time.time() - t_fold, 1)}
            elif quant:
                st, pv, pv_float, m8 = _int8_fold(model, ds, f, quant, out_dir, k, int(job.get("seed", 1337)),
                                                  time.time() + per_fold)
                L_float.append(M.pinball_rows(va["y"], pv_float, Q))
                q8.append(m8)
            else:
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
            if not quant and not members:   # no checkpoint: a measured run can never be found as a parent or teacher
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
        _fold_losses(stats, lm, best_base)
        # Newey-West lag in forecast timestamps: labels overlap for max(horizons) - 1 bars. A config may
        # ask for more (minute bars: a whole session, since losses within one day move together).
        hmax = int(cfg["eval"].get("dm_lag", max(ds.horizons)))
        dm_all = M.diebold_mariano(lm.mean((1, 2)), best_base.mean((1, 2)), tt, lag=hmax)
        dm_ret = M.diebold_mariano(lm[..., 0].mean(1), best_base[..., 0].mean(1), tt, lag=hmax)
        dm_vol = M.diebold_mariano(lm[..., 1].mean(1), best_base[..., 1].mean(1), tt, lag=hmax)
        ret_fair = _ret_fair(ret_m, ret_fair_bases, ret_fair_best, lm[..., 0].mean(1), tt, hmax)
        gb = _gbdt_record(gb_losses, gb_info, lm, classic, tt, hmax)
        clock.end("score")
        if quant:
            # The file a phone would load: the last fold's int8 model, as the float ``model.onnx`` of a
            # trained run is its last fold's.
            last = q8[-1]
            shutil.copyfile(out_dir / f"fold{len(folds) - 1}.int8.onnx", out_dir / "model.onnx")
            onnx = {"onnx_bytes": last["onnx_bytes"], "onnx_max_abs_diff": max(m["max_abs_diff"] for m in q8),
                    "cpu_ms_per_forecast": last["cpu_ms_per_forecast"]}
        elif members:
            # What a device would have to hold and run: every member's last-fold model, so sizes and
            # times are sums (and ``fits_tier`` below is asked of the whole ensemble).
            each = [export_onnx(m, out_dir / f"member{i}.onnx", n_tab) for i, m in enumerate(last_models)]
            onnx = {"onnx_bytes": sum(e["onnx_bytes"] for e in each),
                    "onnx_max_abs_diff": max(e["onnx_max_abs_diff"] for e in each),
                    "cpu_ms_per_forecast": round(sum(e["cpu_ms_per_forecast"] for e in each), 3)}
        else:
            onnx = export_onnx(model, out_dir / "model.onnx", n_tab)
        model.to("cpu")
        counted = last_models if members else [model]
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
            "params": sum(n_params(m) for m in counted), "nonzero_params": sum(nonzero_params(m) for m in counted),
            "peak_vram_gb": peak, **onnx,
        })
        res["fits_tier"] = fits_tier(res, tier)
        if quant:
            res["quantize"] = _int8_record(quant, job["init_from"], lm, np.concatenate(L_float), best_base, tt, hmax, q8)
            res["train"] = {}            # nothing was trained
            res["status"] = "measured"   # a measurement of another run: boards and proposals read "ok" only
        if members:
            res["ensemble"] = _ensemble_record(members, lm, [np.concatenate(a) for a in L_members], best_base, tt,
                                               hmax, [n_params(m) for m in last_models])
            res["train"] = {}
            res["status"] = "measured"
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


def _fold_losses(stats: list[dict], lm: np.ndarray, best_base: np.ndarray) -> None:
    """Each fold's own validation losses, written into its entry of ``folds`` as ``val``: the model and
    the baseline the whole run is scored against (chosen once, over all folds, not per fold), on that
    fold's validation rows. A record only: the score is still computed over all rows together, and the
    row-weighted mean of these is exactly ``pinball.*_model`` / ``*_baseline``. It shows whether an edge
    is there in every fold or comes from one of them. Validation folds only; the holdout has no rows here."""
    start = 0
    for st in stats:
        rows = slice(start, start + st["n_val"])
        start = rows.stop
        m, b = lm[rows], best_base[rows]
        st["val"] = {"ret_model": float(m[..., 0].mean()), "ret_baseline": float(b[..., 0].mean()),
                     "vol_model": float(m[..., 1].mean()), "vol_baseline": float(b[..., 1].mean())}
    if start != len(lm):
        raise AssertionError(f"fold rows {start} do not add up to the scored rows {len(lm)}")


ENSEMBLE_MAX = 8
_PLAIN_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")


def _members(ids: object, eval_version: object, repo: Path, what: str = "ensemble") -> list[tuple[str, Path, dict]]:
    """The runs an ``ensemble`` job averages, or the runs a distil job with a ``teacher`` list learns
    from (``what`` names which, for the error text), as (id, checkpoint folder, recorded result). Each
    must be a finished (``ok``) run of THIS evaluation version whose result is in ``results/`` and whose
    fold checkpoints are on this machine. The version matters for look-ahead, not for tidiness: fold k of
    another version's run may have been trained on bars that are validation rows of fold k here."""
    one = "ensemble member" if what == "ensemble" else what
    if (not isinstance(ids, list) or not 2 <= len(ids) <= ENSEMBLE_MAX or len(set(map(str, ids))) != len(ids)
            or not all(isinstance(i, str) and _PLAIN_ID.fullmatch(i) and ".." not in i for i in ids)):
        raise ValueError(f"{what} must be a list of 2 to {ENSEMBLE_MAX} different run ids"
                         + ("" if what == "ensemble" else " (or one run id, not in a list)"))
    out = []
    for i in ids:
        path = repo / "results" / f"{i}.json"
        rec = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if not isinstance(rec, dict) or rec.get("status") != "ok" or rec.get("eval_version", 1) != eval_version:
            raise ValueError(f"{one} {i} is not a finished run of evaluation version {eval_version} "
                             "in results/: its folds cannot be taken to be this job's folds")
        folder = artifact_dir(i, repo)
        if folder is None:
            raise FileNotFoundError(f"{one} artifacts for {i} not on this machine")
        out.append((i, folder, rec))
    return out


def _same_rows(members: list[tuple[str, Path, dict]], dhash: str, n_folds: int, what: str = "ensemble") -> None:
    """Refuse a member (or one of several teachers) that was trained on other bars or another number of
    folds than this job has (its result says which bars; its folder says how many fold models)."""
    one = "ensemble member" if what == "ensemble" else what
    for i, folder, rec in members:
        if rec.get("data_hash") != dhash:
            raise ValueError(f"{one} {i} was trained on other bars (data_hash {rec.get('data_hash')}, "
                             f"this job {dhash})")
        if len(rec.get("folds") or []) != n_folds or not all((folder / f"fold{k}.pt").is_file() for k in range(n_folds)):
            raise ValueError(f"{one} {i} does not have one model per fold ({n_folds})")


def _ensemble_record(members: list[tuple[str, Path, dict]], lm: np.ndarray, each: list[np.ndarray],
                     best_base: np.ndarray, t: np.ndarray, lag: int, params: list[int]) -> dict:
    """The ``ensemble`` block of a measured result. The result's own ``score`` / ``skill_*`` / ``pinball``
    / ``dm`` are the ensemble's. ``members`` = every member's fold models scored HERE, alone, on the same
    rows against the same baselines (``recorded_score`` is what its own run reported; the two differ in
    the last digits because checkpoints are stored as float16). ``mean_member`` is what one run of the
    recipe is expected to score, ``best_member`` the luckiest of them. ``change`` = ensemble minus the
    mean member (``*_loss``: relative change of the pinball loss, negative = the ensemble is better)
    and ``vs_best`` = ensemble minus the best member's score, with DM tests of the ensemble's losses
    against the best member's (negative statistic = the ensemble has the lower loss).

    The pinball loss is convex in the forecast, so on every row the averaged forecast loses no more
    than the members do on average: ``change.score`` >= 0 always (to rounding). Its sign is arithmetic,
    not a finding; its size, and ``vs_best``, are what there is to read."""
    def skills(a: np.ndarray) -> tuple[float, float]:
        return (float(1 - a[..., 0].mean() / best_base[..., 0].mean()), float(1 - a[..., 1].mean() / best_base[..., 1].mean()))
    sr, sv = skills(lm)
    rows = []
    for (i, _, rec), a, n in zip(members, each, params, strict=True):
        r_, v_ = skills(a)
        rows.append({"id": i, "score": 0.5 * r_ + 0.5 * v_, "skill_ret": r_, "skill_vol": v_,
                     "ret_model": float(a[..., 0].mean()), "vol_model": float(a[..., 1].mean()), "params": int(n),
                     "recorded_score": rec.get("score"), "seed": (rec.get("job") or {}).get("seed")})
    mean = {k: float(np.mean([m[k] for m in rows])) for k in ("score", "skill_ret", "skill_vol", "ret_model", "vol_model")}
    b = max(range(len(rows)), key=lambda j: rows[j]["score"])
    return {"n": len(rows), "members": rows, "mean_member": mean, "best_member": rows[b]["id"],
            "change": {"score": 0.5 * sr + 0.5 * sv - mean["score"],
                       "ret_loss": float(lm[..., 0].mean() / mean["ret_model"] - 1),
                       "vol_loss": float(lm[..., 1].mean() / mean["vol_model"] - 1)},
            "vs_best": {"score": 0.5 * sr + 0.5 * sv - rows[b]["score"],
                        "dm_ret": M.diebold_mariano(lm[..., 0].mean(1), each[b][..., 0].mean(1), t, lag=lag),
                        "dm_vol": M.diebold_mariano(lm[..., 1].mean(1), each[b][..., 1].mean(1), t, lag=lag)}}


CALIBRATION_ROWS = 2048


def _calibration(ds: Dataset, f, seed: int, rows: int = CALIBRATION_ROWS, batch: int = 256) -> tuple[np.ndarray, list[dict]]:
    """Rows the activation ranges of a statically quantised model are taken from: a seeded sample of
    the fold's TRAINING block (never its early-stopping slice or validation block, whose rows the int8
    model is then scored on). Inputs only, no labels. Returns the dataset rows chosen and the batches."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(f.train, size=min(rows, len(f.train)), replace=False))
    return idx, [{"x": np.asarray(ds.X[idx[i:i + batch]], np.float32), "tab": np.asarray(ds.tab[idx[i:i + batch]], np.float32)}
                 for i in range(0, len(idx), batch)]


def _int8_fold(model: PatchNet, ds: Dataset, f, method: str, out_dir: Path, k: int, seed: int,
               deadline: float) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """One fold of a ``quantize`` job: export the fold's float model, quantise it, and forecast the
    fold's validation rows with both files through onnxruntime on the CPU. Returns the fold's stats, the
    int8 forecasts, the float forecasts and the two files' size and latency."""
    t0 = time.time()
    n_tab = ds.tab.shape[1]
    fp, ip = out_dir / f"fold{k}.float.onnx", out_dir / f"fold{k}.int8.onnx"
    export_onnx(model, fp, n_tab)
    idx, calib = _calibration(ds, f, seed + k) if method == "static" else (np.zeros(0, np.int64), None)
    Q8.quantize(fp, ip, method, calib)
    X, tab = ds.X.subset(f.val), ds.tab[f.val]
    batch = predict_batch(model, cap=1024)
    pv_float = Q8.ort_predict(fp, X, tab, batch, deadline)
    pv = Q8.ort_predict(ip, X, tab, batch, deadline)
    one = (np.asarray(X[:1], np.float32), np.asarray(tab[:1], np.float32))
    mf, mi = Q8.measure(fp, *one), Q8.measure(ip, *one)
    fp.unlink()
    st = {"peak_vram_gb": 0.0, "seconds": round(time.time() - t0, 1), "calibration_rows": int(len(idx))}
    return st, pv, pv_float, {**mi, "float_onnx_bytes": mf["onnx_bytes"], "float_cpu_ms_per_forecast": mf["cpu_ms_per_forecast"],
                              "max_abs_diff": float(np.abs(pv - pv_float).max()) if len(pv) else 0.0}


def _int8_record(method: str, parent: str, lm: np.ndarray, lf: np.ndarray, best_base: np.ndarray, t: np.ndarray,
                 lag: int, q8: list[dict]) -> dict:
    """The ``quantize`` block of a measured result. The result's own ``score`` / ``skill_*`` / ``pinball``
    / ``dm`` are the int8 model's; ``float`` is the same fold models before quantisation, forecast
    through onnxruntime on the same rows and scored against the same baselines; ``change`` is int8 minus
    float (``*_loss``: relative change of the pinball loss, positive = int8 is worse) with a DM test of
    the two models' losses against each other (negative statistic = int8 has the lower loss)."""
    def skills(a: np.ndarray) -> tuple[float, float]:
        return (float(1 - a[..., 0].mean() / best_base[..., 0].mean()), float(1 - a[..., 1].mean() / best_base[..., 1].mean()))
    (sr8, sv8), (srf, svf) = skills(lm), skills(lf)
    last = q8[-1]
    return {"method": method, "parent": parent, "reduce_range": Q8.REDUCE_RANGE,
            "float": {"ret_model": float(lf[..., 0].mean()), "vol_model": float(lf[..., 1].mean()), "skill_ret": srf,
                      "skill_vol": svf, "score": 0.5 * srf + 0.5 * svf, "onnx_bytes": last["float_onnx_bytes"],
                      "cpu_ms_per_forecast": last["float_cpu_ms_per_forecast"]},
            "change": {"score": 0.5 * (sr8 - srf) + 0.5 * (sv8 - svf),
                       "ret_loss": float(lm[..., 0].mean() / lf[..., 0].mean() - 1),
                       "vol_loss": float(lm[..., 1].mean() / lf[..., 1].mean() - 1),
                       "dm_ret": M.diebold_mariano(lm[..., 0].mean(1), lf[..., 0].mean(1), t, lag=lag),
                       "dm_vol": M.diebold_mariano(lm[..., 1].mean(1), lf[..., 1].mean(1), t, lag=lag),
                       "onnx_bytes": last["onnx_bytes"] / last["float_onnx_bytes"] - 1,
                       "cpu_ms_per_forecast": last["cpu_ms_per_forecast"] / last["float_cpu_ms_per_forecast"] - 1},
            "max_abs_diff": max(m["max_abs_diff"] for m in q8)}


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
