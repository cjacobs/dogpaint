# Decisions

Choices we've committed to, newest first, each with the reason and the evidence. The research
questions themselves and day-to-day findings live in `EXPERIMENTS.md` (plan and research log).

## 2026-12-11: Research first; deployment track paused

**Decision:** Stop the deployment work (Track B) and start a semantic-painting proof of concept
(Track A) with regular, non-distilled models that keep their text encoder. Work in marimo notebooks
and judge results qualitatively first.

**Why:** Track B was choosing distillation targets, runtimes and compression before we knew whether
painting with semantic colors works, which mechanism to use, or how painting should feel. Those
answers will shape the app, and they may overturn Track B's assumptions: a fixed palette with no
text encoder, single-concept strokes, and a 1-step model.

**What this means for the decisions below:** The Track B decisions (Phases 1–4) are *provisional
engineering findings*, not commitments. They are measured and worth keeping, but only the eval-set
tooling carries straight into Track A. Revisit the rest once Track A has picked a mechanism.

---

# Track B: Deployment feasibility (paused)

The decisions below were made for single-concept "dog" brushing with 1-step distilled models and a
50 ms real-time budget on the Mac. Phases are in order.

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

## Phase 3: Zero-training quality (`notebooks/03_sdedit_quality.py`, `results/phase3.parquet`)

The README §3 loop (encode → noise to strength *s* → 1–2 steps toward "a photo of a dog"
→ decode → feathered blend) over all 200 eval samples. Grid: 3 backbones × 2 tiny AEs ×
s ∈ {0.5…0.8} × {1, 2} steps. Calibration rows: `__brush__` (raw paint) and `__target__`
(the real cutout, i.e. the ceiling).

| Config (best per backbone) | clip P(dog) | dog IoU | dog found | leakage | ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `__target__` (ceiling) | 0.69 | 0.73 | 79% | 0.00 | — |
| **SDXS-512 + TAESD, s=0.7, 1 step** | **0.52** | **0.22** | **34%** | 0.08 | **36** |
| SD-Turbo + SDXS-tiny, s=0.8, 1 step | 0.45 | 0.24 | 42% | 0.15 | 63 |
| BK-SDM-Tiny (any) | ≤ 0.12 | ≈ 0 | ≈ 0% | — | 40 |
| `__brush__` (no model) | 0.01 | 0.00 | 0% | 0.00 | 0 |

**Decisions**

* **Backbone: SDXS-512.** It matches SD-Turbo's quality at ~half the latency, and
  is the only one inside the 50 ms budget that works. **SD-Turbo** stays as the
  fallback and as a candidate *teacher* for distillation.
* **Drop BK-SDM-Tiny as an off-the-shelf option.** Undistilled, it produces mush at 1–2
  steps, and the SD 1.5 LCM-LoRA can't load into it (pruned shapes). It remains a
  possible *student architecture* if we step-distill ourselves.
* **1 step only.** SDXS is a one-step model: re-noising for a second step wrecks it
  (IoU 0.22 → 0.02). SD-Turbo's 2-step is no better than its 1-step either. This
  removes the 2-step latency problem from Phase 2.
* **Strength ≈ 0.7** for SDXS. Below that the paint stays paint; above it, leakage rises
  with no gain in IoU.
* **Autoencoder: TAESD** (provisional). TAESD and the SDXS tiny AE trade places by
  backbone, and their differences are within noise. TAESD is the default because it
  is maintained and has sibling decoders for other latent spaces.

**Failure modes (training targets for Stage 1)** — see the unblended outputs in the
notebook's "Try it by hand" view:

1. **Ignores the silhouette.** It draws *a* dog, often a frontal face close-up, rather
   than the brushed pose. The blend then crops it. Main cause of the IoU gap
   (0.22 vs. 0.73) → needs real spatial conditioning (Phase 5) and domain fine-tuning.
2. **Generates backgrounds.** The raw output fills the canvas with sky, grass, or a
   studio backdrop. Leakage is 0.08 at s=0.7 and 0.14 at s=0.8. The mask blend hides
   it, but it wastes capacity and bleeds at the feathered edge → neutral-background
   training (README §2).
3. **Low-contrast brushes fail.** Gray-on-gray and olive blobs are the worst samples:
   these get unrelated objects or nothing.
4. **Portrait prior.** Full-body strokes get turned into head shots.

**Metric caveat:** Mask R-CNN finds a dog in only 79% of the *real* cutouts, so the
detection metrics (IoU, found rate) under-count. Compare configs against
`__target__`, not against 1.0. CLIP P(dog) and the detection metrics disagree on some
samples (e.g. a clear dog face cropped by the blend scores P(dog)=0.86 but IoU 0).

## Phase 4 (partial): Runtimes

Static 256 px, fp16, SDXS-512 U-Net + TAESD, one update (encode + 1 step + decode).
Accuracy is PSNR against PyTorch fp32.

| Runtime | U-Net | Encode | Decode | Total | U-Net accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Core AI, Neural Engine | 16.5 ms | 3.7 ms | 8.2 ms | **28.5 ms** | 45 dB |
| Core AI, GPU | 24.5 ms | 6.6 ms | 5.1 ms | 36.1 ms | 87.5 dB |
| PyTorch MPS (Phase 2) | 24.0 ms | 5.2 ms | 6.4 ms | 35.6 ms | — |
| MLX | 29.2 ms | 6.0 ms | 6.8 ms | 42.0 ms | 83.6 dB |

* **Toolchain:** Core AI (`coreai-torch` + `coreai-build`) replaces coremltools. **Target:** Mac only.
  **App runtime:** undecided, so Core AI and MLX are measured equally.
* The Neural Engine is fastest, but its 45 dB U-Net accuracy is below the ~50 dB usually expected
  for fp16. Whether that shows in images was not checked.
* Compression probes on the U-Net: int8 per-channel is 313 MB (2×) at 51 dB; 6-bit palettization is
  236 MB (2.65×) at 45 dB. The full sweep was not run (≈1.5 h, mostly palettization).
* Export notes: nearest-neighbor upsampling is rewritten as `repeat_interleave` to keep it on the
  GPU. SDXS's U-Net has no middle block and uses `only_cross_attention` at its top level; the MLX port
  needed both.
