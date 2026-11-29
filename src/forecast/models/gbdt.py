"""LightGBM quantile baseline on tabular features (rung 2: the scaffold's "first real model").

What a tree model knows that HAR does not: non-linear use of the HAR regressors, and a handful of
summaries of the last ``WINDOW`` bars (signed and market returns at 1 / 5 / 20 bars, range, volume,
gap, downside share, largest move). One booster per (horizon, target, quantile), pinball objective.

Three layers, so the loop can use it without ever risking a training job:

- ``features``: numpy only. Row i reads the last ``WINDOW`` bars of its own window (bars <= i) and its
  own ``tab`` row, nothing else, so it is as causal as the windows are (leakage test). ``WINDOW`` is
  shorter than every lookback a job may use, so the features, and with them this baseline, are the same
  for every job of a track whatever its lookback.
- ``LgbmQuantile``: the common model interface (``models/base.py``). Imports ``lightgbm`` only when used.
- ``baseline_losses``: what ``run_job`` calls. The baseline depends on the bars and the folds, not on the
  job, so it is fitted once per machine and track and its per-row validation losses are cached under
  ``data/baselines/`` (git-ignored). The fit runs in a child process: a missing package, a crash inside
  native code, a clash of OpenMP runtimes with torch or a hang costs this side reading and nothing else.
  A failure is remembered too (same key), so a broken install is not retried by every job.

Fitted on the training block (subsampled to ``MAX_ROWS`` rows, seeded), early-stopped on the purged
early-stopping slice, never on the validation block.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

VERSION = 1            # bump when features or parameters change: cached losses of older code are not reused
WINDOW = 20            # bars of the window the features read; every job's lookback is longer
MAX_ROWS = 300_000     # training rows per fold (seeded subsample); more rows did not help 18 features
MAX_ES = 100_000       # early-stopping rows per fold
ROUNDS, STOP = 200, 20
TIMEOUT = 45 * 60      # seconds the child may take before it is killed and the reading dropped
EPS = 1e-8
PARAMS = {
    "objective": "quantile", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 200,
    "lambda_l2": 1.0, "max_bin": 63, "verbosity": -1,
    # Same trees on every run and machine: fixed seed and thread count, row-wise histograms.
    "deterministic": True, "force_row_wise": True, "seed": 0, "num_threads": 4,
}
WINDOW_FEATURES = ["ret_1", "ret_5", "ret_20", "abs_1", "max_abs_20", "down_share_20", "range_1", "range_5",
                   "range_rv_20", "volz_1", "volz_5", "mkt_1", "mkt_5", "mkt_20", "gap_1"]


def _tail(X, lo: int, hi: int) -> np.ndarray:
    """Rows lo..hi of the windows, last ``WINDOW`` bars only: [n, C, WINDOW] float64. ``X`` is a lazy
    ``features.build.Windows`` (its bars are read directly, the full lookback is never materialised) or
    a plain [n, C, L] array."""
    if hasattr(X, "ch") and hasattr(X, "end"):
        e = X.end[lo:hi]
        return X.ch[e[:, None] + np.arange(-WINDOW + 1, 1)].transpose(0, 2, 1).astype(np.float64)
    return np.asarray(X[lo:hi])[..., -WINDOW:].astype(np.float64)


def features(X, tab: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """[n, tab columns + len(WINDOW_FEATURES)] float32. Channel order is ``features.build.CHANNELS``
    (ret, abs_ret, range, vol_z, mkt_ret, gap). Returns are divided by the window's own realised
    volatility, like the targets are by rv20, so one model serves every symbol and regime."""
    n = len(tab)
    if X.shape[-1] < WINDOW:
        raise ValueError(f"windows of {X.shape[-1]} bars, the tabular features need {WINDOW}")
    out = np.empty((n, tab.shape[1] + len(WINDOW_FEATURES)), np.float32)
    out[:, :tab.shape[1]] = tab
    for lo in range(0, n, chunk):
        w = _tail(X, lo, min(lo + chunk, n))
        r, rng, vz, mkt, gap = w[:, 0], np.maximum(w[:, 2], 0.0), w[:, 3], w[:, 4], w[:, 5]
        s = np.sqrt((r * r).mean(1)) + EPS
        rng20 = rng.mean(1) + EPS
        cols = [
            r[:, -1] / s, r[:, -5:].sum(1) / (s * np.sqrt(5.0)), r.sum(1) / (s * np.sqrt(float(WINDOW))),
            np.abs(r[:, -1]) / s, np.abs(r).max(1) / s,
            np.sqrt((np.minimum(r, 0.0) ** 2).mean(1)) / s,
            np.log((rng[:, -1] + EPS) / rng20), np.log((rng[:, -5:].mean(1) + EPS) / rng20), np.log(rng20 / s),
            vz[:, -1], vz[:, -5:].mean(1),
            mkt[:, -1] / s, mkt[:, -5:].sum(1) / (s * np.sqrt(5.0)), mkt.sum(1) / (s * np.sqrt(float(WINDOW))),
            gap[:, -1] / s,
        ]
        out[lo:lo + len(w), tab.shape[1]:] = np.clip(np.nan_to_num(np.stack(cols, axis=1)), -50.0, 50.0)
    return out


def _subsample(n: int, cap: int) -> np.ndarray | slice:
    """A seeded sample of ``cap`` rows in their original order (its own generator: the global random
    state, which the training run depends on, is not touched)."""
    if n <= cap:
        return slice(None)
    return np.sort(np.random.default_rng(0).choice(n, cap, replace=False))


class LgbmQuantile:
    """Common interface. ``fit`` early-stops on ``val`` if given (the loop passes the purged
    early-stopping slice of the training block, never the validation block)."""

    def __init__(self, quantiles: list[float], params: dict | None = None, rounds: int = ROUNDS, stop: int = STOP):
        self.q, self.params, self.rounds, self.stop = list(quantiles), {**PARAMS, **(params or {})}, rounds, stop
        self.models: list[str] = []      # booster text, in (horizon, target, quantile) order
        self.shape: tuple[int, int] = (0, 2)
        self.best: list[int] = []

    def fit(self, train: dict, val: dict | None = None, config: dict | None = None) -> dict:
        Fv, yv = (features(val["X"], val["tab"]), val["y"]) if val is not None else (None, None)
        return self.fit_features(features(train["X"], train["tab"]), train["y"], Fv, yv)

    def fit_features(self, F: np.ndarray, y: np.ndarray, Fv: np.ndarray | None = None,
                     yv: np.ndarray | None = None) -> dict:
        import lightgbm as lgb

        self.shape, self.models, self.best = (y.shape[1], y.shape[2]), [], []
        # Small folds (tests, a short minute history) must still be able to split.
        params = {**self.params, "min_data_in_leaf": max(5, min(int(self.params["min_data_in_leaf"]), len(F) // 20))}
        for h in range(y.shape[1]):
            for tg in range(y.shape[2]):
                dtrain = lgb.Dataset(F, y[:, h, tg].astype(np.float64), free_raw_data=False)
                dval = None if Fv is None else lgb.Dataset(Fv, yv[:, h, tg].astype(np.float64), reference=dtrain)
                for a in self.q:
                    cb = [] if dval is None else [lgb.early_stopping(self.stop, verbose=False)]
                    b = lgb.train({**params, "alpha": float(a)}, dtrain, self.rounds,
                                  valid_sets=None if dval is None else [dval], callbacks=cb)
                    it = int(b.best_iteration or b.current_iteration())
                    self.best.append(it)
                    self.models.append(b.model_to_string(num_iteration=it))
        return {"rounds_mean": float(np.mean(self.best)), "rows": int(len(F)), "features": int(F.shape[1])}

    def predict(self, X, tab: np.ndarray) -> np.ndarray:
        return self.predict_features(features(X, tab))

    def predict_features(self, F: np.ndarray) -> np.ndarray:
        import lightgbm as lgb

        H, T = self.shape
        out = np.empty((len(F), H, T, len(self.q)), np.float32)
        it = iter(self.models)
        for h in range(H):
            for tg in range(T):
                for qi in range(len(self.q)):
                    out[:, h, tg, qi] = lgb.Booster(model_str=next(it)).predict(F, num_threads=self.params["num_threads"])
        return np.sort(out, axis=-1)     # separate boosters can cross; the interface promises they do not

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"q": self.q, "shape": self.shape, "models": self.models}), encoding="utf-8")

    def load(self, path: Path) -> None:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.q, self.shape, self.models = d["q"], tuple(d["shape"]), d["models"]

    def vram_estimate(self, config: dict | None = None) -> float:
        return 0.0


def cache_key(dhash: str, ds, folds: list, quantiles: list[float]) -> str:
    """Everything the baseline's validation losses depend on: code version, bars, rows, folds, labels."""
    h = hashlib.sha256(json.dumps([VERSION, PARAMS, ROUNDS, STOP, MAX_ROWS, MAX_ES, WINDOW, dhash, list(quantiles),
                                   list(ds.horizons), list(ds.tab_names)], sort_keys=True).encode())
    for f in folds:
        for idx in (f.train, f.es, f.val):
            h.update(np.ascontiguousarray(ds.t[idx]).tobytes())
            h.update(np.ascontiguousarray(ds.sym[idx]).tobytes())
        h.update(np.ascontiguousarray(ds.y[f.val]).tobytes())
    return h.hexdigest()[:16]


def baseline_losses(ds, folds: list, quantiles: list[float], dhash: str, repo: Path,
                    timeout: float = TIMEOUT) -> tuple[list[np.ndarray] | None, dict]:
    """Per-row validation pinball loss [n_val, H, 2] of the LightGBM baseline for every fold, and a
    small record for the result. ``(None, {"error": ...})`` if it cannot be had: never raises."""
    try:
        from forecast.evaluation.metrics import pinball_rows

        key = cache_key(dhash, ds, folds, quantiles)
        base = Path(repo) / "data" / "baselines"
        hit, failed = base / f"gbdt-{key}.npz", base / f"gbdt-{key}.failed"
        if hit.exists():
            with np.load(hit) as z:
                info = json.loads(str(z["info"]))
                return [z[f"l{k}"] for k in range(len(folds))], {**info, "cached": True, "key": key}
        if failed.exists():
            return None, {"error": failed.read_text(encoding="utf-8")[:300], "cached": True, "key": key}
        if importlib.util.find_spec("lightgbm") is None:
            return None, {"error": "lightgbm is not installed on this machine", "key": key}
        t0 = time.time()
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base, ignore_cleanup_errors=True) as tmp:
            arrays: dict[str, np.ndarray] = {"q": np.asarray(quantiles, np.float64)}
            for k, f in enumerate(folds):
                tr, es = f.train[_subsample(len(f.train), MAX_ROWS)], f.es[_subsample(len(f.es), MAX_ES)]
                for name, idx in (("tr", tr), ("es", es), ("va", f.val)):
                    arrays[f"F{name}{k}"] = features(ds.X.subset(idx), ds.tab[idx])
                arrays[f"ytr{k}"], arrays[f"yes{k}"] = ds.y[tr], ds.y[es]
            src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            np.savez(src, **arrays)
            del arrays
            err = _run_child(src, dst, len(folds), timeout)
            if err is None:
                with np.load(dst) as z:
                    info = {**json.loads(str(z["info"])), "minutes": round((time.time() - t0) / 60, 2)}
                    losses = [pinball_rows(ds.y[f.val], z[f"p{k}"], list(quantiles)).astype(np.float32)
                              for k, f in enumerate(folds)]
                if not all(np.isfinite(a).all() for a in losses):
                    err = "non-finite forecasts"
            if err is not None:
                failed.write_text(err, encoding="utf-8")
                return None, {"error": err[:300], "key": key}
            part = Path(tmp) / "losses.npz"
            np.savez(part, info=json.dumps(info), **{f"l{k}": a for k, a in enumerate(losses)})
            os.replace(part, hit)
        return losses, {**info, "cached": False, "key": key}
    except Exception as e:  # a side reading: whatever goes wrong here must not cost the job
        return None, {"error": f"{type(e).__name__}: {e}"[:300]}


def _run_child(src: Path, dst: Path, n_folds: int, timeout: float) -> str | None:
    """Fit and forecast in a child process. Returns None on success, else what went wrong."""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[2])      # so the child finds ``forecast`` as we did
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "forecast.models.gbdt", str(src), str(dst), str(n_folds)]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return f"timed out after {int(timeout)} s"
    if p.returncode != 0 or not dst.exists():
        return f"child exited {p.returncode}: {(p.stderr or p.stdout or '').strip()[-240:]}"
    return None


def _child(src: str, dst: str, n_folds: int) -> None:
    import lightgbm as lgb

    out, rounds, rows, n_feat = {}, [], [], 0
    with np.load(src) as z:
        q = [float(a) for a in z["q"]]
        for k in range(n_folds):
            m = LgbmQuantile(q)
            st = m.fit_features(z[f"Ftr{k}"], z[f"ytr{k}"], z[f"Fes{k}"], z[f"yes{k}"])
            out[f"p{k}"] = m.predict_features(z[f"Fva{k}"])
            rounds.append(st["rounds_mean"])
            rows.append(st["rows"])
            n_feat = st["features"]
    info = {"version": VERSION, "lightgbm": lgb.__version__, "rounds_mean": round(float(np.mean(rounds)), 1),
            "rows": rows, "features": n_feat}
    np.savez(dst, info=json.dumps(info), **out)


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2], int(sys.argv[3]))
