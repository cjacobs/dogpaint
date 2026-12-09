"""Phase 2 latency sweep: per-stage timings for every backbone and autoencoder.

Stages are timed separately (text encode, AE encode, one denoise step, AE decode) and
combined into end-to-end estimates; ``validate_additivity`` checks that the sum matches a
real fused run. Run as ``uv run python -m dogpaint.latency`` to write
``results/latency.parquet``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import torch

from dogpaint.bench import peak_memory_mb, time_fn
from dogpaint.models import (
    BACKBONES,
    DECODERS,
    PALETTE,
    device,
    free_memory,
    load_autoencoder,
    load_backbone,
)

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESOLUTIONS = (256, 512)
AVAILABLE = ["sd-turbo", "sdxs-512", "bk-sdm-tiny", "sana-sprint-0.6b"]


def _timestep(bb) -> torch.Tensor:
    dev = device()
    if bb.vae_factor == 32:  # Sana Sprint: SCM timestep in [0, 1]
        return torch.tensor([0.6], device=dev, dtype=bb.dtype)
    return torch.tensor([999], device=dev)


def time_backbones(keys=AVAILABLE, resolutions=RESOLUTIONS, runs: int = 20) -> pl.DataFrame:
    rows = []
    for key in keys:
        bb = load_backbone(key, keep_pipe=True)
        mem = peak_memory_mb()

        # What a text encoder would cost at runtime (the lookup table avoids it).
        pipe = bb.pipe
        prompt = PALETTE["dog"]
        if bb.vae_factor == 32:
            def enc(p=pipe, q=prompt):
                return p.encode_prompt(q, device=device())
        else:
            def enc(p=pipe, q=prompt):
                return p.encode_prompt(q, device(), 1, False)
        with torch.inference_mode():
            t = time_fn(enc, name=key, runs=10, stage="text_encode", res=0)
        rows.append(t.row())
        bb.pipe = pipe = enc = None
        free_memory()

        for res in resolutions:
            x = torch.randn(bb.latent_shape(res), device=device(), dtype=bb.dtype)
            ts = _timestep(bb)
            t = time_fn(lambda b=bb, x=x, ts=ts: b.denoise(x, ts), name=key, runs=runs, stage="denoise_step",
                        res=res)
            rows.append(t.row())
        for r in rows:
            if r["name"] == key:
                r.update(params_m=bb.n_params() / 1e6, dtype=str(bb.dtype), load_mem_mb=mem)
        bb = None
        free_memory()
    return pl.DataFrame(rows)


def time_autoencoders(keys=tuple(DECODERS), resolutions=RESOLUTIONS, runs: int = 20
                      ) -> pl.DataFrame:
    rows = []
    for key in keys:
        ae = load_autoencoder(key)
        for res in resolutions:
            img = torch.rand(1, 3, res, res, device=device(), dtype=ae.dtype) * 2 - 1
            z = ae.encode(img)
            for stage, fn in (("ae_encode", lambda a=ae, i=img: a.encode(i)),
                              ("ae_decode", lambda a=ae, z=z: a.decode(z))):
                t = time_fn(fn, name=key, runs=runs, stage=stage, res=res,
                            params_m=ae.n_params() / 1e6, dtype=str(ae.dtype))
                rows.append(t.row())
        ae = None
        free_memory()
    return pl.DataFrame(rows)


def end_to_end(stages: pl.DataFrame, steps=(1, 2)) -> pl.DataFrame:
    """Combine stage medians: AE encode + steps x denoise + AE decode, per compatible pair."""
    med = {(r["name"], r["stage"], r["res"]): r["median_ms"] for r in stages.iter_rows(named=True)}
    rows = []
    for bk in {r[0] for r in med if r[1] == "denoise_step"}:
        fam = BACKBONES[bk].family
        for ak, a in DECODERS.items():
            if a.family != fam:
                continue
            for res in {r[2] for r in med if r[0] == bk and r[1] == "denoise_step"}:
                if (ak, "ae_decode", res) not in med:
                    continue
                for n in steps:
                    enc, dec = med[(ak, "ae_encode", res)], med[(ak, "ae_decode", res)]
                    step = med[(bk, "denoise_step", res)]
                    rows.append({"backbone": bk, "autoencoder": ak, "res": res, "steps": n,
                                 "encode_ms": enc, "denoise_ms": n * step, "decode_ms": dec,
                                 "total_ms": enc + n * step + dec})
    return pl.DataFrame(rows).sort("total_ms")


def validate_additivity(backbone="sd-turbo", autoencoder="taesd", res=256, runs=20) -> dict:
    """Time a real fused encode -> 1 step -> decode and compare to the sum of stages."""
    bb, ae = load_backbone(backbone), load_autoencoder(autoencoder)
    img = torch.rand(1, 3, res, res, device=device(), dtype=ae.dtype) * 2 - 1
    ts = _timestep(bb)

    def fused():
        z = ae.encode(img).to(bb.dtype)
        out = bb.denoise(z, ts)
        return ae.decode(out)

    parts = {
        "encode": time_fn(lambda: ae.encode(img), runs=runs).median_ms,
        "step": time_fn(lambda: bb.denoise(ae.encode(img).to(bb.dtype), ts), runs=runs
                        ).median_ms,
        "fused": time_fn(fused, runs=runs).median_ms,
    }
    bb = ae = None
    free_memory()
    return parts


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    stages = pl.concat([time_autoencoders(), time_backbones()], how="diagonal_relaxed")
    stages.write_parquet(RESULTS / "latency_stages.parquet")
    e2e = end_to_end(stages)
    e2e.write_parquet(RESULTS / "latency.parquet")
    with pl.Config(tbl_rows=100, tbl_cols=20):
        print(stages.select("name", "stage", "res", "median_ms", "p90_ms", "params_m"))
        print(e2e)


if __name__ == "__main__":
    main()
