# Model-Selection Experiments

The goal is to choose the **backbone, conditioning approach, autoencoder, step-distillation starting point, and runtime** before training anything. Every decision below is made by measuring on the target machine (M4 Pro, 64 GB) rather than relying on paper numbers.

Notebooks are **marimo** (`notebooks/*.py`, run with `uv run marimo edit`). Shared code goes in a small package so the notebooks stay thin and the numbers stay comparable.

---

## Working Assumptions (change these if they're wrong)

| Assumption | Default | Why it matters |
| :--- | :--- | :--- |
| Latency budget per stroke update | **≤ 50 ms end-to-end** (encode → denoise → decode), stretch goal 33 ms | Rules backbones in or out |
| Patch size | **256×256** primary, 512×512 secondary | Determines latent size and per-step cost |
| Concept palette | `dog` first; `cat`, `cloud`, `erase` later | Keeps the data and evals small |
| Steps | 1–2 at inference | Pick backbones that already work at 1–4 steps |

---

## Phase 0 — Setup (½ day)

* `uv init` the project with dependencies `torch`, `diffusers`, `transformers`, `accelerate`, `mlx`, `coremltools`, `marimo`, `pycocotools`, `open_clip_torch`, `lpips`, `pillow`, `numpy`, `polars`.
* Layout:
  ```
  dogpaint/          # shared code
    models.py        # loaders: one function per candidate backbone / decoder
    bench.py         # timing harness (warmup, MPS sync, median/p90)
    brush.py         # synthetic crude-brush generator
    metrics.py       # CLIP score, LPIPS, mask leakage, background hallucination
  notebooks/         # marimo notebooks, one per experiment
  data/              # gitignored
  results/           # CSV/parquet per experiment (committed); images gitignored
  ```
* `bench.py` must call `torch.mps.synchronize()` around timed regions and discard the first few runs. Otherwise MPS numbers are meaningless.

---

## Phase 1 — Data Slice + Brush Generator (½–1 day, can run alongside Phase 2)

Needed for every quality experiment and later for training, so it gets built first.

* Pull the COCO 2017 `dog` instances (val set first, ~200 images; train set later) with masks.
* `brush.py`: from GT mask + image → crude brush stroke via morphological dilation, Gaussian blur, and color quantization (k-means to 2–4 colors), with randomized strength. Also produce the neutral-background composite of the cutout.
* Notebook **`01_brush_generator.py`**: sliders for dilation/blur/quantization; side-by-side GT / brush / composite. **Output:** frozen generator parameters + a fixed 200-sample eval set.

---

## Phase 2 — Latency Sweep (1–2 days)

**Question:** which backbone + decoder combinations can fit the budget at all?

**Backbone candidates (all with off-the-shelf few-step weights):**

| Candidate | Why it's in the running | Notes |
| :--- | :--- | :--- |
| **SD-Turbo** (SD 2.1, ADD-distilled) | 1-step baseline, well supported in diffusers and MLX | ~865M U-Net; reference point |
| **SDXS-512** | Built specifically for 1-step real-time use; tiny U-Net | Ships with a matching tiny VAE |
| **BK-SDM-Tiny** (+ LCM-LoRA) | Pruned SD 1.x; easy to distill further | Needs LCM-LoRA for few steps |
| **Sana-0.6B / Sana-Sprint** | DiT + 32× DC-AE → very small latents | Check whether a tiny decoder exists for DC-AE; DiT attention may be harder to run on the ANE |
| *(upper bound)* SDXL-Turbo | Shows the quality ceiling | Expected to miss the budget |

**Decoder candidates:** full SD VAE, TAESD (TAESDXL for SDXL), SDXS tiny VAE, and DC-AE (for Sana).

**Measure** (PyTorch MPS, fp16, batch 1, at 256 and 512): text-embedding lookup (verify the precomputed `embeddings.pt` is identical to live encoding), encode, a single denoise step, decode, and total time for 1 and 2 steps. Also record peak memory.

Notebook **`02_latency.py`**: runs the sweep and writes `results/latency.parquet`, with an interactive bar chart of the stacked stage times against the budget line.

**Decision gate:** keep the 2–3 combos whose 1-step total time is under ~2× budget on MPS. Core ML/MLX should recover a good chunk of that, so near misses survive to Phase 4.

---

## Phase 3 — Zero-Training Quality on the Real Loop (2–3 days)

**Question:** how good is the SDEdit paint loop with off-the-shelf weights, and how much does domain training need to fix?

* Run the README §3 loop (crop → noise to strength *s* → 1–2 steps with `"dog"` → feathered alpha blend) over the 200-sample eval set.
* Sweep strength `s ∈ {0.5, 0.6, 0.7, 0.8}` × steps `{1, 2}` × each surviving backbone.
* **Metrics** (`metrics.py`):
  * **Concept fidelity:** CLIP score vs. "a photo of a dog" inside the mask.
  * **Silhouette adherence:** IoU between the brush mask and a segmenter's dog mask on the output.
  * **Leakage:** pixel change outside the mask (before blending — this shows what the model *wants* to do).
  * **Background hallucination:** non-dog segments created inside the context margin.
  * **LPIPS** vs. the GT cutout (loose, since many outputs are valid).
* Notebook **`03_sdedit_quality.py`**: image grid that filters by backbone/strength/steps, plus a metrics table. Add a simple drawing canvas (an anywidget inside marimo) to try strokes by hand. Eyeballing this matters as much as the numbers.

**Output:** a quality-vs-latency scatter per combo, and a list of failure modes (e.g., "adds grass," "loses the silhouette at s<0.6"). Those failure modes become the training targets for Stage 1.

---

## Phase 4 — Runtime Feasibility: Core ML vs. MLX (2–3 days)

**Question:** can the leading 1–2 combos actually run fast on device, and on which compute unit?

* **MLX:** port/run via `mlx-examples` stable_diffusion (it supports SD-Turbo). Measure fp16, then 8-bit and 4-bit weight quantization.
* **Core ML:** convert the U-Net/DiT and the decoder with `coremltools` (Apple's `ml-stable-diffusion` converters are a starting point). Compare `CPU_AND_NE` vs. `CPU_AND_GPU`, fp16 vs. W8 vs. W4 palettized, and keep the conditioning projections and norms in FP16 per the README.
* Check the ANE op coverage early, since unsupported ops silently fall back to the CPU. Use Xcode's Core ML performance report to confirm placement.
* Re-run a 50-sample subset of the Phase 3 metrics on the quantized outputs to catch quality loss.

Notebook **`04_runtime.py`** produces a comparison table of the runtime × precision × compute unit for each combo, showing latency and quality delta.

**Decision gate:** pick **one backbone + one decoder + one runtime** as the target for Stages 1–3 of the training plan.

---

## Phase 5 — Conditioning Approach Spike (1–2 days, after Phase 4)

**Question:** is SDEdit + mask blending enough, or do we need the 9-channel inpaint input or a T2I-Adapter?

* Compare, on the chosen backbone where weights exist:
  * (a) SDEdit + blend (Phase 3 baseline)
  * (b) a pretrained inpainting variant (e.g., SD 2 inpainting with LCM-LoRA), as a stand-in for the 9-channel design
  * (c) a pretrained sketch T2I-Adapter (SD 1.5/SDXL)
* Use the same metrics, with emphasis on leakage and silhouette adherence.

**Output:** a conditioning choice, plus an estimate of what has to be trained from scratch (e.g., "add a 9-ch input conv to SDXS and fine-tune").

---

## Deliverable

`results/DECISIONS.md` has one table recording the chosen backbone, decoder, conditioning, step-distillation starting point, runtime, and precision. Each row links to the notebook and numbers that justify it. That table is the handoff into README §2 Stage 1 (domain fine-tuning).

**Rough total:** ~1.5–2 weeks of part-time work. Phases 1 and 2 can run in parallel.

## Open Questions

1. Is ≤ 50 ms the right budget, or is ~100 ms (one update per stroke segment) acceptable? That changes which backbones are viable.
2. Is the final app native (Swift + Core ML) or Python/MLX? If it's native, Phase 4 should weight Core ML/ANE results heavily.
3. Is canvas resolution fixed? That affects whether 512 patches matter at all.
