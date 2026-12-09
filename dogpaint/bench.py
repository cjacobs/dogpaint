"""Timing harness that gives comparable numbers across PyTorch (MPS/CPU), MLX and Core ML.

GPU work on MPS and MLX is asynchronous, so a naive ``time.perf_counter()`` around a call
measures only how long it took to *enqueue* the work. Every timed region here is fenced
by a device synchronize, and the first ``warmup`` runs (kernel compilation, graph
capture, ANE model load) are discarded.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal

Backend = Literal["torch", "mlx", "none"]


def sync(backend: Backend = "torch") -> None:
    """Block until all queued device work has finished."""
    if backend == "torch":
        import torch

        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
    elif backend == "mlx":
        import mlx.core as mx

        mx.synchronize()


@dataclass
class Timing:
    """Summary of repeated runs, in milliseconds."""

    name: str
    median_ms: float
    p90_ms: float
    min_ms: float
    mean_ms: float
    runs: int
    meta: dict = field(default_factory=dict)

    def row(self) -> dict:
        """Flatten to a dict suitable for a polars DataFrame row."""
        d = asdict(self)
        meta = d.pop("meta")
        return {**d, **meta}


def time_fn(
    fn: Callable[[], object],
    *,
    name: str = "",
    runs: int = 20,
    warmup: int = 3,
    backend: Backend = "torch",
    **meta,
) -> Timing:
    """Time ``fn`` over ``runs`` calls after ``warmup`` discarded calls.

    For MLX, ``fn`` should ``mx.eval`` its outputs (MLX is lazy); ``sync`` then waits for
    the computation to finish. Extra keyword arguments are stored in ``Timing.meta``
    (e.g. ``model="sd-turbo", res=256, stage="decode"``).
    """
    for _ in range(warmup):
        fn()
    sync(backend)

    samples = []
    for _ in range(runs):
        sync(backend)
        t0 = time.perf_counter()
        fn()
        sync(backend)
        samples.append((time.perf_counter() - t0) * 1000)

    samples.sort()
    return Timing(
        name=name,
        median_ms=statistics.median(samples),
        p90_ms=samples[min(len(samples) - 1, int(0.9 * len(samples)))],
        min_ms=samples[0],
        mean_ms=statistics.fmean(samples),
        runs=runs,
        meta=meta,
    )


def peak_memory_mb() -> float | None:
    """Memory currently held by the MPS allocator, in MB (None if not on MPS)."""
    import torch

    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**20
    return None
