"""int8 versions of an exported ONNX model, and forecasts from an ONNX file through onnxruntime.

Backlog item "Phone tier: int8 quantisation ... kept only if skill holds". Nothing here trains. A
``quantize`` job (``loop/run_job.py``) exports each fold model of a finished run, quantises it here and
scores both files on that fold's validation rows, so the int8 model's loss sits next to the float
model's on the same rows and against the same baselines.

Two methods, both onnxruntime's own, with its default settings except ``REDUCE_RANGE`` (nothing here
was tuned):

* ``dynamic``: weights stored as int8, activations quantised at run time from each batch's own range.
  Needs no data. Convolutions become ``ConvInteger``, which onnxruntime's CPU kernels run slowly.
* ``static``: weights (per channel) and the inputs / outputs of Conv and Gemm as int8 in QDQ form, the
  activation ranges fixed beforehand from calibration rows (min / max). The caller hands over those
  rows: TRAINING rows of the fold only, never validation rows (a leakage test keeps it so).

The normalisation, GELU and the quantile head (softplus, cumulative sum) stay in float in both: only
Conv / Gemm / MatMul are quantised.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

METHODS = ("dynamic", "static")
OPS = ["Conv", "Gemm", "MatMul"]
# 7-bit weights, in BOTH methods. On x86 CPUs without VNNI (some GitHub runners, older desktops)
# onnxruntime's int8 kernels add pairs of products in 16 bits, which saturates at full 8-bit range: the
# same file then forecasts differently from one machine to the next. Measured 2026-12-22 on the three fold
# models of tests/test_quantize.py, max |int8 - float| with VNNI / on an emulated CPU without it: static
# 0.06 / 0.64 and dynamic 0.03 / 1.03 at full range, 0.05 / 0.05 and 0.04 / 0.04 at reduced range.
# A result's ``quantize`` block records it; one without the field was measured at full range (before
# 2026-12-22).
REDUCE_RANGE = True
# The int8 file of a tier champion and the note that says which measurement it is the file of. Both sit
# in the champion's own folder, ``models/<run>/``, next to the float ``model.onnx``: never a folder of
# their own, so nothing can take an int8 file for a run (``kept_int8`` below, ``loop/worker.py``).
INT8_FILE = "model.int8.onnx"
INT8_NOTE = "model.int8.json"
_PLAIN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_int8_note(folder: Path, measurement: str, parent: str) -> None:
    """Say which ``quantize`` job made ``folder / INT8_FILE`` (written by the worker that measured it)."""
    f = folder / INT8_FILE
    note = {"measurement": measurement, "parent": parent, "method": "static", "bytes": f.stat().st_size,
            "sha256": sha256(f)}
    (folder / INT8_NOTE).write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")


def kept_int8(folder: Path, run: str, tier: str, results: list[dict], version: int | str, limit: float) -> dict | None:
    """The measured result behind ``folder / INT8_FILE`` if that file may stand in for the float model
    of ``run``, else None. The note and the results are worker-written data, so every link is checked
    here: the note names a ``measured`` result of this version and tier whose parent is ``run``, made
    by static quantisation; the file is byte for byte the one the note was written for (sha256) and has
    the size that result recorded; and the measurement holds (its change in score is a finite number
    no worse than ``limit``, the tier's limit fixed before the first measurement)."""
    f, n = folder / INT8_FILE, folder / INT8_NOTE
    try:
        if not f.is_file() or not n.is_file() or n.stat().st_size > 4096:
            return None
        note = json.loads(n.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict):
        return None
    mid, digest = note.get("measurement"), note.get("sha256")
    if not isinstance(mid, str) or not _PLAIN_ID.fullmatch(mid) or not isinstance(digest, str):
        return None
    if note.get("parent") != run or digest != sha256(f):
        return None
    for r in results:
        q = r.get("quantize") if isinstance(r.get("quantize"), dict) else {}
        chg = q.get("change") if isinstance(q.get("change"), dict) else {}
        c = chg.get("score")
        if (r.get("id") == mid and r.get("status") == "measured" and r.get("eval_version", 1) == version
                and r.get("tier") == tier and q.get("parent") == run and q.get("method") == "static"
                and r.get("onnx_bytes") == f.stat().st_size
                and isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c) and c >= limit):
            return r
    return None


def quantize(src: Path, dst: Path, method: str, calib: Iterable[dict] | None = None) -> None:
    """Write the int8 version of ``src`` to ``dst``. ``calib`` (``static`` only): batches
    ``{"x": [n, C, L] float32, "tab": [n, T] float32}`` the activation ranges are taken from."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    if method not in METHODS:
        raise ValueError(f"quantize: {method!r} is not one of {METHODS}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if method == "dynamic":
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=OPS,
                         reduce_range=REDUCE_RANGE)
        return
    batches = list(calib or [])
    if not batches:
        raise ValueError("static quantisation needs calibration rows")

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it: Iterator[dict] = iter(batches)

        def get_next(self) -> dict | None:
            return next(self.it, None)

    quantize_static(str(src), str(dst), _Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    reduce_range=REDUCE_RANGE, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=OPS)


def session(path: Path, threads: int = 0):
    """An onnxruntime CPU session; ``threads`` 0 = onnxruntime's default (all cores)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_predict(path: Path, X, tab: np.ndarray, batch: int = 1024, deadline: float | None = None) -> np.ndarray:
    """Forecasts ``[n, H, 2, Q]`` of the ONNX file for rows ``X`` (lazy windows or an array) and ``tab``.
    Raises ``TimeoutError`` once ``deadline`` (a ``time.time()`` value) has passed: int8 convolutions can
    be many times slower than float ones on a desktop CPU, and a measurement must not hold the GPU's
    queue for hours."""
    sess = session(path)
    out = []
    for i in range(0, len(X), batch):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError(f"scoring {path.name} ran past the job's budget at row {i} of {len(X)}")
        out.append(sess.run(None, {"x": np.asarray(X[i:i + batch], np.float32),
                                   "tab": np.asarray(tab[i:i + batch], np.float32)})[0])
    return np.concatenate(out) if out else np.zeros((0, 0, 2, 0), np.float32)


def measure(path: Path, x1: np.ndarray, tab1: np.ndarray, n: int = 50) -> dict:
    """File size and single-thread CPU time per one-row forecast (after one warm-up call, which
    ``export_onnx`` does not make: compare a float and an int8 file measured here, both)."""
    sess = session(path, threads=1)
    feed = {"x": np.asarray(x1, np.float32), "tab": np.asarray(tab1, np.float32)}
    sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, feed)
    return {"onnx_bytes": path.stat().st_size, "cpu_ms_per_forecast": round((time.perf_counter() - t0) / n * 1000, 3)}
