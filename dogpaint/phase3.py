"""Phase 3 sweep: zero-training paint-loop quality over the eval set.

Grid: backbone × autoencoder × strength × steps, plus two calibration rows: the brush
itself (``__brush__``, what you get with no model) and the ground-truth cutout
(``__target__``, the ceiling). Blended outputs go to ``data/phase3/<config>/``;
metrics go to ``results/phase3.parquet``. Run: ``uv run python -m dogpaint.phase3``.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import polars as pl
from PIL import Image

from dogpaint.brush import DATA, load_eval_set
from dogpaint.latency import RESULTS
from dogpaint.metrics import Scorer
from dogpaint.models import free_memory, load_autoencoder, load_backbone
from dogpaint.paint import blend, sdedit

OUT = DATA / "phase3"
BACKBONES = ["sdxs-512", "sd-turbo", "bk-sdm-tiny"]
AUTOENCODERS = ["taesd", "sdxs-tiny"]
STRENGTHS = [0.5, 0.6, 0.7, 0.8]
STEPS = [1, 2]
BATCH = 8


def config_name(bb: str, ae: str, s: float, n: int) -> str:
    return f"{bb}__{ae}__s{int(s * 100)}__n{n}"


def _batches(samples, size=BATCH):
    for i in range(0, len(samples), size):
        yield samples[i: i + size]


def _stack(batch, key):
    return np.stack([s[key] for s in batch])


def _score_config(scorer, samples, name, meta, make):
    """``make(batch) -> (blended, raw)``; saves blends as JPEG and returns metric rows."""
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, gen_s = [], 0.0
    for batch in _batches(samples):
        t0 = time.perf_counter()
        blended, raw = make(batch)
        gen_s += time.perf_counter() - t0
        scores = scorer.score(blended, _stack(batch, "mask"), _stack(batch, "gt_mask"),
                              _stack(batch, "target"), raw)
        for s, b, sc in zip(batch, blended, scores):
            Image.fromarray(b).save(out_dir / f"{s['stem']}.jpg", quality=90)
            rows.append({"config": name, **meta, "stem": s["stem"], **sc})
    print(f"{name}: {len(samples)} samples, generation {gen_s:.1f}s", flush=True)
    return rows


def run(samples=None, backbones=BACKBONES, autoencoders=AUTOENCODERS, strengths=STRENGTHS,
        steps=STEPS) -> pl.DataFrame:
    if samples is None:
        _, samples = load_eval_set(DATA / "eval" / "dog_256")
    scorer = Scorer()
    rows = []

    calib = {"__brush__": lambda b: (_stack(b, "brush"), _stack(b, "brush")),
             "__target__": lambda b: (_stack(b, "target"), _stack(b, "target"))}
    for name, make in calib.items():
        meta = {"backbone": name, "autoencoder": "", "strength": 0.0, "steps": 0}
        rows += _score_config(scorer, samples, name, meta, make)

    aes = {k: load_autoencoder(k) for k in autoencoders}
    for bk in backbones:
        bb = load_backbone(bk)
        for (ak, ae), s, n in itertools.product(aes.items(), strengths, steps):
            def make(b, bb=bb, ae=ae, s=s, n=n):
                brush = _stack(b, "brush")
                raw = sdedit(bb, ae, brush, strength=s, steps=n, seed=int(b[0]["idx"]))
                return np.stack([blend(r, c["brush"], c["mask"]) for r, c in zip(raw, b)]), raw
            meta = {"backbone": bk, "autoencoder": ak, "strength": s, "steps": n}
            rows += _score_config(scorer, samples, config_name(bk, ak, s, n), meta, make)
        bb = None
        free_memory()

    df = pl.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.write_parquet(RESULTS / "phase3.parquet")
    return df


def summarize(df: pl.DataFrame) -> pl.DataFrame:
    return (df.group_by("config", "backbone", "autoencoder", "strength", "steps")
            .agg(pl.col("clip_p_dog", "clip_sim", "dog_iou", "dog_fill", "leakage",
                        "lpips").mean(),
                 pl.col("dog_found").mean().alias("dog_found_rate"),
                 (pl.col("other_objs") > 0).mean().alias("hallucination_rate"))
            .sort("dog_iou", descending=True))


if __name__ == "__main__":
    df = run()
    with pl.Config(tbl_rows=100, tbl_cols=20, float_precision=3):
        print(summarize(df).drop("config"))
