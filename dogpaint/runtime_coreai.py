"""Load and run exported Core AI assets synchronously, with a chosen compute unit.

Picking a compute unit needs the OS Core AI framework, so this module sets
``USE_OS_COREAI=1`` before importing the runtime. The in-package runtime only supports
default specialization.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
from coreai.runtime import (
    AIModel,
    ComputeUnitKind,
    NDArray,
    SpecializationOptions,
)

UNITS = {
    "default": None,
    "gpu": ComputeUnitKind.gpu,  # classmethods: called in _options
    "neural_engine": ComputeUnitKind.neural_engine,
    "cpu": ComputeUnitKind.cpu,
}

_LOOP = asyncio.new_event_loop()


def _options(unit: str) -> SpecializationOptions:
    if unit == "default":
        return SpecializationOptions.default()
    if unit == "cpu":
        return SpecializationOptions.cpu_only()
    return SpecializationOptions.from_preferred_compute_unit_kind(UNITS[unit]())


class CoreAIFunction:
    """A loaded asset's ``main`` function, callable with numpy arrays."""

    def __init__(self, path: Path, unit: str = "default", name: str | None = None):
        self.path, self.unit = Path(path), unit
        self.model = _LOOP.run_until_complete(AIModel.load(self.path, _options(unit)))
        self.fn = self.model.load_function(name or self.model.function_names[0])

    def __call__(self, **inputs: np.ndarray) -> dict[str, np.ndarray]:
        out = _LOOP.run_until_complete(self.fn({k: NDArray(v) for k, v in inputs.items()}))
        return {k: v.numpy() for k, v in out.items()}


def psnr(ref: np.ndarray, x: np.ndarray) -> float:
    """PSNR in dB with the reference's peak-to-peak range as the signal."""
    ref, x = ref.astype(np.float64), x.astype(np.float64)
    mse = np.mean((ref - x) ** 2)
    peak = ref.max() - ref.min()
    return float("inf") if mse == 0 else float(20 * np.log10(peak) - 10 * np.log10(mse))
