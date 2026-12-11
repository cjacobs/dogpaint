"""Phase 4 weight-compression exploration for the SDXS U-Net (coreai-opt).

Follows the coreai-skills ``model-compression-exploration`` protocol:

* ``get_model()``          – fresh SDXS U-Net wrapper, fp32 on CPU
* ``get_reference_data()`` – *real* inputs: 4 eval-set brushes encoded with TAESD,
                             noised to the Phase 3 strength (t=699), plus the "dog"
                             embedding (random latents would give meaningless PSNR)
* quality                  – PSNR of the predicted noise vs. the uncompressed model

Records go to ``results/compression/results.jsonl``.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dogpaint.brush import DATA, load_eval_set
from dogpaint.export_coreai import UNetWrapper
from dogpaint.latency import RESULTS

SKILL_SCRIPTS = Path.home() / (".claude/plugins/cache/coreai-models/coreai-skills/0.1.0/skills/"
                               "model-compression-exploration/scripts")
OUT = RESULTS / "compression"
REF_STEMS = ("0000", "0042", "0135", "0146")  # mix of good and failed Phase 3 samples
T_STRENGTH = 699


def _skill_helpers():
    if str(SKILL_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SKILL_SCRIPTS))
    import compression_metrics
    import quality_metrics
    return compression_metrics, quality_metrics


_CACHE: dict = {}


def _components():
    """Load the U-Net weights and dog embedding once; fresh copies are cloned from these."""
    if "unet" not in _CACHE:
        from dogpaint.models import free_memory, load_autoencoder, load_backbone

        bb = load_backbone("sdxs-512", dtype=torch.float32)
        _CACHE["unet"] = bb.denoiser.to("cpu").eval()
        _CACHE["text"] = bb.cond["dog"]["encoder_hidden_states"].to("cpu", torch.float32)
        _CACHE["ae"] = load_autoencoder("taesd", dtype=torch.float32)
        free_memory()
    return _CACHE


def get_model() -> torch.nn.Module:
    import copy

    return UNetWrapper(copy.deepcopy(_components()["unet"])).eval()


def get_reference_data() -> tuple[torch.Tensor, ...]:
    if "data" not in _CACHE:
        from dogpaint.paint import ALPHAS, to_tensor

        c = _components()
        _, samples = load_eval_set(DATA / "eval" / "dog_256")
        brush = np.stack([s["brush"] for s in samples if s["stem"] in REF_STEMS])
        z0 = c["ae"].encode(to_tensor(brush)).float().cpu()
        noise = torch.randn(z0.shape, generator=torch.Generator().manual_seed(0))
        a = ALPHAS[T_STRENGTH].item()
        zt = a**0.5 * z0 + (1 - a) ** 0.5 * noise
        n = len(zt)
        _CACHE["data"] = (zt, torch.full((n,), float(T_STRENGTH)),
                          c["text"].expand(n, -1, -1).contiguous())
    return _CACHE["data"]


def append_record(rec: dict, path: Path | None = None) -> None:
    path = path or OUT / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def run_config(name: str, group: str, apply, baseline: torch.Tensor, fp16_mb: float) -> dict:
    """Apply one compression config to a fresh model, score it, and return the record."""
    cm, qm = _skill_helpers()
    data = get_reference_data()
    prepared = compressor = model = None
    try:
        model = get_model()
        t0 = time.perf_counter()
        prepared, compressor = apply(model, data)
        prepared.eval()
        with torch.no_grad():
            out = prepared(*data)
        secs = time.perf_counter() - t0
        specs = cm.extract_layer_specs(prepared, quantizer=compressor)
        size = cm.compute_compressed_size_mb(specs)
        metrics = qm.compute_quality_metrics(out, baseline, ["psnr"])
        rec = {"group": group, "config": {"name": name}, "time_taken": secs,
               "output_quality_metrics": metrics,
               "compression_metrics": {
                   "average_bitwidth": cm.compute_average_bitwidth(specs),
                   "compression_ratio": cm.compression_ratio(fp16_mb, size),
                   "theoretical_model_size": size}}
    except Exception as e:  # noqa: BLE001 -- recorded so one bad config can't stop a sweep
        rec = {"group": group, "config": {"name": name}, "error": f"{type(e).__name__}: {e}"}
    finally:
        prepared = compressor = model = None
        gc.collect()
    return rec


def baseline() -> tuple[torch.Tensor, float]:
    cm, _ = _skill_helpers()
    m = get_model()
    with torch.no_grad():
        out = m(*get_reference_data()).detach().clone()
    return out, cm.fp16_baseline_mb(m)
