"""How busy the GPU is while a job trains: utilisation sampled from a background thread.

The loop recorded peak memory and wall-clock minutes but not whether the GPU was computing: a nano job
peaks at 0.65 GB of 16 and nothing said if the card sat idle next to it (asked 2026-11-28). ``GpuLoad``
wraps a block of work and reads the driver's utilisation figure (percent of the sampling period in
which a kernel was running) every second or few.

Rules of this module:

* It is a measurement, never a reason for a job to fail: every reading is wrapped, a reader that
  raises or returns nonsense is dropped for the rest of the process, and with no reader left the
  result simply has no load fields. On a CPU run nothing is started at all.
* It draws no random numbers and touches no tensor, so training is the same with and without it.
* No new dependency: ``torch.cuda.utilization`` is used if its NVML binding happens to be installed,
  else the ``nvidia-smi`` program that ships with the driver, else nothing.

The figure is for the whole card (GPU 0), not for this process: a game or a browser on the same
machine counts too. Read it together with ``peak_vram_gb`` and the worker's ``vram_free_gb``.
"""
from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Sequence


def _nvml() -> float:
    import torch

    return float(torch.cuda.utilization(0))


def _smi() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "--id=0"],
        capture_output=True, text=True, timeout=10, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console window on Windows
    return float(out.stdout.strip().splitlines()[0])


# (name recorded in the result, reader, seconds between readings). Starting a program costs more than
# a library call, so nvidia-smi is asked less often.
READERS: tuple[tuple[str, Callable[[], float], float], ...] = (("nvml", _nvml, 1.0), ("nvidia-smi", _smi, 5.0))
_dead: set[str] = set()   # readers that failed in this process; not tried again


class GpuLoad:
    """``with GpuLoad(device) as load: ...`` then ``load.stats()``. Inactive unless ``device == "cuda"``."""

    def __init__(self, device: str, readers: Sequence[tuple[str, Callable[[], float], float]] | None = None):
        chosen = READERS if readers is None else readers
        self._readers = [r for r in chosen if r[0] not in _dead] if device == "cuda" else []
        self.samples: list[float] = []
        self.source: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read(self) -> float | None:
        while self._readers:
            name, fn, _ = self._readers[0]
            try:
                v = float(fn())
                if 0.0 <= v <= 100.0:
                    self.source = name
                    return v
            except Exception:   # a missing binding, no nvidia-smi, a driver hiccup: all the same here
                pass
            _dead.add(name)
            self._readers.pop(0)
        return None

    def _loop(self) -> None:
        try:
            while self._readers and not self._stop.wait(self._readers[0][2]):
                v = self._read()
                if v is None:
                    return
                self.samples.append(v)
        except Exception:
            return

    def __enter__(self) -> GpuLoad:
        if self._readers:
            try:
                self._thread = threading.Thread(target=self._loop, name="gpu-load", daemon=True)
                self._thread.start()
            except Exception:
                self._thread = None
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)   # a hung nvidia-smi is abandoned, not waited for

    def stats(self) -> dict:
        """``gpu_util_mean`` / ``gpu_util_peak`` in percent and the number of readings behind them;
        empty if there was no reading (CPU, no reader, or a block shorter than one interval)."""
        s = list(self.samples)
        if not s:
            return {}
        return {"gpu_util_mean": round(sum(s) / len(s), 1), "gpu_util_peak": round(max(s), 1),
                "gpu_util_samples": len(s)}


def card_util(device: str = "cuda", readings: int = 3, gap: float = 1.0,
              readers: Sequence[tuple[str, Callable[[], float], float]] | None = None) -> float | None:
    """The LOWEST of a few utilisation readings of the whole card, in percent; None without a reader.
    Asked by the worker between its own jobs, when this process is not computing: what is left is
    other programs (a game, a render, another training run). The lowest reading, so the tail of the
    worker's own last job or one short spike does not count as somebody using the card. A measurement
    like everything here: never raises."""
    try:
        load = GpuLoad(device, readers=readers)
        got: list[float] = []
        for k in range(max(1, readings)):
            if k:
                time.sleep(gap)
            v = load._read()
            if v is None:
                return None
            got.append(v)
        return min(got)
    except Exception:
        return None


def summary(folds: list[dict], source: str | None) -> dict | None:
    """One figure for a job from its folds' readings (mean weighted by readings), or None."""
    parts = [f for f in folds if f.get("gpu_util_samples")]
    n = sum(f["gpu_util_samples"] for f in parts)
    if not n:
        return None
    return {"mean": round(sum(f["gpu_util_mean"] * f["gpu_util_samples"] for f in parts) / n, 1),
            "peak": max(f["gpu_util_peak"] for f in parts), "samples": n, "source": source}
