# Experiments: Plan and Research Log

Two tracks. **Track A** (active) asks whether painting with semantic colors works and how it should
feel. **Track B** (paused) asked how a fast on-device version could be built. It ran first, and its
results wait in `results/DECISIONS.md` until Track A says what is worth making fast.

Notebooks are **marimo** (`uv run marimo edit notebooks/<name>.py`). Track A notebooks are numbered
`r01`, `r02`, …; Track B's are `00`–`03`.

---

## Track A: Semantic painting proof of concept (active)

### Ground rules

* **Model:** a regular, non-distilled Stable Diffusion with its text encoder: **SD 1.5 at 512×512**
  first, for the broadest choice of ControlNets, adapters and inpainting variants; **SDXL** if quality
  becomes the bottleneck. Use a standard sampler at 20–30 steps, with classifier-free guidance.
* **Speed doesn't matter yet.** A few seconds per image on the M4 Pro is fine. Don't optimize until a
  result is worth optimizing.
* **Judge by eye first.** Every notebook shows the painted map next to the output and has a canvas for
  free painting. Numbers come later and answer specific questions.

### Shared pieces to build (in `dogpaint/`, as notebooks need them)

* **Semantic palette:** a small table of `concept → (display color, prompt text)`, e.g.
  `dog → brown, "a dog"`. Converts a painted RGB map into one mask per concept by nearest palette
  color, tolerating anti-aliased stroke edges.
* **Palette canvas:** a version of `PaintCanvas` with concept buttons instead of a color picker, plus
  an eraser. Painted maps can be saved and reloaded.
* **Test paintings:** 6–10 fixed layouts drawn in code so results are comparable across mechanisms,
  for example:
  sky over grass with a dog in the middle · two dogs · dog and cat side by side · a beach (sky, sea,
  sand) · clouds in a sky · a tiny dog in a big field · a dog-shaped silhouette vs. a crude blob of the
  same size.

### Experiments

| # | Notebook | Question | What it does |
| :--- | :--- | :--- | :--- |
| r01 | `r01_semantic_palette.py` | Does the simplest thing work? | Palette + canvas. Mechanism **A** (SDEdit from the painted colors, one combined prompt) vs. **B** (segmentation ControlNet, with palette concepts mapped to ADE20K classes) on the test paintings |
| r02 | `r02_regional_attention.py` | Can any concept be tied to any region? | Mechanism **C**: cross-attention masking ("paint with words"). Sweep how strongly regions are enforced and for how many steps |
| r03 | `r03_region_denoising.py` | Does per-region denoising give cleaner regions? | Mechanism **D**: MultiDiffusion-style per-region predictions combined by mask each step; look at seams and coherence |
| r04 | `r04_incremental_inpainting.py` | What is it like to paint *incrementally*? | Mechanism **E**: each new stroke inpaints only its region with its concept; earlier content stays put |
| r05 | `r05_compare.py` | Which mechanism wins, and where? | Grid of all mechanisms × test paintings, plus light metrics: **layout agreement** (a semantic segmenter's map of the output vs. the painted map) and **per-region concept score** (CLIP on each region) |

Follow-ups once a mechanism looks promising (README questions 3–6):

* **Appearance:** does the painted color shade the result (a brown vs. a white dog region)? Can a
  concept carry modifiers ("a sleeping dog")?
* **Stroke precision:** blob vs. silhouette vs. outline. Reuse the Phase 1 brush generator to make
  crude versions of real COCO masks.
* **Unpainted space:** invent a background, keep the canvas, or treat it as a "background" concept?
* **Interaction:** whole-image vs. local regeneration, seed locking for stability between strokes,
  erasing and overpainting.

### Research log

Newest first. Record surprises, failures and anything that changes the plan, with links to
notebooks and result images.

* **2026-12-11: Direction change.** Track B was moving toward distillation, compression and runtime
  choices before we knew whether semantic painting works or how it should behave. Track B is paused,
  and Track A starts with full, non-distilled models.
* **2026-12-11 (from Track B, Phase 3): single-concept brushing with a 1-step model.** Painting a
  crude dog-colored blob and asking SDXS for "a photo of a dog" produced a recognizable dog only about
  a third of the time. The common failures say something about the research problem itself:
  * **It ignores the shape.** The model draws *a* dog (often a front-facing head shot) instead of
    the painted pose, and the mask then crops it. → Shape adherence needs real spatial conditioning,
    not just a starting image (mechanisms B–E).
  * **It wants to paint a scene.** Outside the stroke it generates sky, grass or a studio backdrop.
    → Painting a *whole* scene of concepts, as Track A does, may suit the model better than isolated
    objects on blank canvas.
  * **Low-contrast strokes fail.** Gray-on-gray blobs become unrelated objects. → With SDEdit, the
    painted colors matter as much as the prompt (README question 3).

---

## Track B: Deployment feasibility (paused 2026-12-11)

Single-concept "dog" brushing with 1-step distilled models, aimed at a real-time Mac app. Details and
numbers are in `results/DECISIONS.md`.

| Phase | Notebook / code | Outcome |
| :--- | :--- | :--- |
| 0. Setup | `00_env_check.py` | uv project, timing harness |
| 1. Data + brush generator | `01_brush_generator.py`, `dogpaint/brush.py` | 200-dog eval set with synthetic crude brushes (reusable for Track A stroke-precision tests) |
| 2. Latency sweep | `02_latency.py` | SDXS-512 + TAESD ≈ 36 ms per update at 256 px on PyTorch MPS; Sana and full VAE far too slow |
| 3. Zero-training quality | `03_sdedit_quality.py` | Best 1-step result: dog detected in 34% of samples (vs. 79% for real dogs); failure modes in the research log above |
| 4. Runtimes (partial) | `dogpaint/export_coreai.py`, `dogpaint/mlx_sd/`, `dogpaint/compress.py` | fp16 at 256 px: Core AI Neural Engine 28.5 ms, Core AI GPU 36 ms, MLX 42 ms; compression sweep not run |

**If resumed:** finish Phase 4 (compression sweep, and image quality of the Neural Engine's lower-precision
output), then Phase 5 (conditioning approach). Both should be re-scoped around whatever mechanism Track A
picks. A fixed palette with no text encoder, and a 1-step model, may not survive Track A's findings.
