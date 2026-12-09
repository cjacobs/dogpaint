# Model-Selection Decisions

Running record of what each phase decided and why. The final table (backbone, decoder,
conditioning, step-distillation start, runtime, precision) is filled in at the end of
Phase 5; until then this file records the gates as they're passed.

## Phase 1: Eval set (`notebooks/01_brush_generator.py`)

* **200 dog instances**, 256×256 square crops around the object: all 74 qualifying
  `val2017` instances, topped up with 126 from the **end** of the `train2017` list.
  **Training must exclude `brush.train_holdout_ids()`.**
* "Qualifying" = non-crowd, ≥ 5% of image area, bbox not touching the image border
  (cut-off dogs make half-silhouettes; this filter removed ~1/3 of instances).
* Brush params: `BrushParams()` defaults (dilate 0.04, edge blur 0.04, edge noise 0.25,
  3 colors, color blur 0.08, gray 0.5 background). They are stored in
  `data/eval/dog_256/index.json`. If you retune in the notebook, rebuild the set before
  Phase 3.

## Phase 2: Latency gate (`notebooks/02_latency.py`, `results/latency*.parquet`)

PyTorch MPS, batch 1, fp16 (Sana in bf16), median of 20 runs.

| Backbone | Params | 1 step @256 | 1 step @512 | Best 1-step total @256 (tiny AE) |
| :--- | ---: | ---: | ---: | ---: |
| SDXS-512 | 328 M | 24 ms | 63 ms | **36 ms** ✅ under budget |
| BK-SDM-Tiny | 323 M | 29 ms | 145 ms | **40 ms** ✅ under budget |
| SD-Turbo | 866 M | 50 ms | 128 ms | 61 ms, within 2× |
| Sana-Sprint 0.6B | 594 M | 53 ms | 95 ms | 219 ms ❌ |

| Autoencoder | Params | enc + dec @256 | enc + dec @512 |
| :--- | ---: | ---: | ---: |
| TAESD | 2.4 M | 12 ms | 36 ms |
| SDXS tiny AE | 2.4 M | 13 ms | 36 ms |
| Full SD VAE | 84 M | 106 ms | 421 ms |
| DC-AE (Sana) | 312 M | 166 ms | 601 ms |

**Decisions**

* **Advance to Phase 3:** SDXS-512, BK-SDM-Tiny, SD-Turbo, each at 256 with a tiny AE.
  SDXS at 512 (99 ms) is kept as the only 512 option still within 2× budget.
* **Drop Sana-Sprint.** The DiT itself is fine, but DC-AE costs 166 ms per encode+decode
  at 256 in any precision (bf16/fp16/fp32 all ≈100 ms decode), and no tiny decoder
  exists for its latent space.
* **Drop the full SD VAE** for the live loop: it alone costs 2× the budget at 256.
  It stays available as a "final render" option.
* **TAESD vs. SDXS tiny AE:** same architecture and speed, so Phase 3 picks between
  them on quality.
* **2-step sampling** is over budget on MPS for every model (≥ 60 ms). It is only
  revisited if Phase 4 runtimes are much faster.
* The text-encoder lookup is worth it: live encoding would add 9–16 ms (CLIP), or
  230 ms (Gemma, Sana).

**Caveats:** These numbers are PyTorch-on-MPS only. Phase 4 (Core ML/ANE, MLX,
quantization) may change the ranking. In particular, BK-SDM-Tiny's step at 512 is
slower than SD-Turbo's despite 1/3 the parameters, which suggests it's dominated by
attention at the highest resolution rather than by FLOPs.
